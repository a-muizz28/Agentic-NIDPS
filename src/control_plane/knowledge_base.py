"""ChromaDB-based knowledge base for historical incident storage and retrieval."""

import json
import logging
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict, field

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer
from transformers.utils import logging as hf_logging
import numpy as np
import os

logger = logging.getLogger(__name__)


@dataclass
class IncidentRecord:
    """Represents a security incident stored in the knowledge base."""
    timestamp: str
    pattern_type: str
    source_ip: str
    action_taken: str
    outcome: str
    llm_reasoning: str
    severity: int = 0
    attack_type: str = ""
    confidence: float = 0.0
    affected_flows: int = 0
    response_time_ms: float = 0.0
    additional_context: Dict[str, Any] = field(default_factory=dict)
    
    def to_document(self) -> str:
        """Convert incident to searchable document text."""
        return (
            f"Security incident on {self.timestamp}. "
            f"Pattern type: {self.pattern_type}. "
            f"Source IP: {self.source_ip}. "
            f"Attack type: {self.attack_type}. "
            f"Severity level: {self.severity}. "
            f"Action taken: {self.action_taken}. "
            f"Outcome: {self.outcome}. "
            f"LLM reasoning: {self.llm_reasoning}. "
            f"Confidence: {self.confidence:.2f}. "
            f"Affected flows: {self.affected_flows}."
        )
    
    def to_metadata(self) -> Dict[str, Any]:
        """Convert to ChromaDB metadata format (no nested dicts)."""
        return {
            "timestamp": self.timestamp,
            "pattern_type": self.pattern_type,
            "source_ip": self.source_ip,
            "action_taken": self.action_taken,
            "outcome": self.outcome,
            "severity": self.severity,
            "attack_type": self.attack_type,
            "confidence": self.confidence,
            "affected_flows": self.affected_flows,
            "response_time_ms": self.response_time_ms,
            "llm_reasoning": self.llm_reasoning[:500] if self.llm_reasoning else "",  # Truncate for metadata
            "additional_context_json": json.dumps(self.additional_context)
        }


@dataclass
class ConfigChangeRecord:
    """Represents a configuration change stored in the knowledge base."""
    timestamp: str
    parameter_changed: str
    old_value: str
    new_value: str
    reason: str
    impact_observed: str
    triggered_by: str = ""
    success: bool = True
    rollback_performed: bool = False
    metrics_before: Dict[str, float] = field(default_factory=dict)
    metrics_after: Dict[str, float] = field(default_factory=dict)
    
    def to_document(self) -> str:
        """Convert config change to searchable document text."""
        return (
            f"Configuration change on {self.timestamp}. "
            f"Parameter: {self.parameter_changed} changed from {self.old_value} to {self.new_value}. "
            f"Reason: {self.reason}. "
            f"Triggered by: {self.triggered_by}. "
            f"Success: {self.success}. "
            f"Impact observed: {self.impact_observed}. "
            f"Rollback performed: {self.rollback_performed}."
        )
    
    def to_metadata(self) -> Dict[str, Any]:
        """Convert to ChromaDB metadata format."""
        return {
            "timestamp": self.timestamp,
            "parameter_changed": self.parameter_changed,
            "old_value": str(self.old_value),
            "new_value": str(self.new_value),
            "reason": self.reason[:500] if self.reason else "",
            "impact_observed": self.impact_observed[:500] if self.impact_observed else "",
            "triggered_by": self.triggered_by,
            "success": self.success,
            "rollback_performed": self.rollback_performed,
            "metrics_before_json": json.dumps(self.metrics_before),
            "metrics_after_json": json.dumps(self.metrics_after)
        }


@dataclass
class SimilarIncident:
    """Represents a similar incident found via similarity search."""
    incident: IncidentRecord
    similarity_score: float
    distance: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "incident": asdict(self.incident),
            "similarity_score": self.similarity_score,
            "distance": self.distance
        }


class EmbeddingCache:
    """Cache for embeddings to avoid recomputation."""
    
    def __init__(self, max_size: int = 10000):
        self._cache: Dict[str, List[float]] = {}
        self._max_size = max_size
        self._hits = 0
        self._misses = 0
    
    def _compute_hash(self, text: str) -> str:
        """Compute hash of text for cache key."""
        return hashlib.md5(text.encode()).hexdigest()
    
    def get(self, text: str) -> Optional[List[float]]:
        """Get cached embedding if available."""
        key = self._compute_hash(text)
        if key in self._cache:
            self._hits += 1
            return self._cache[key]
        self._misses += 1
        return None
    
    def put(self, text: str, embedding: List[float]) -> None:
        """Store embedding in cache."""
        if len(self._cache) >= self._max_size:
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]
        
        key = self._compute_hash(text)
        self._cache[key] = embedding
    
    def stats(self) -> Dict[str, Any]:
        """Return cache statistics."""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0.0
        return {
            "size": len(self._cache),
            "max_size": self._max_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": hit_rate
        }


class KnowledgeBase:
    """
    ChromaDB-based knowledge base for storing and retrieving historical
    security incidents and configuration changes.
    
    Features:
    - Persistent storage across runs
    - Semantic similarity search using sentence-transformers
    - Embedding caching for performance
    - Separate collections for incidents and config changes
    - Trend analysis for configuration optimization
    """
    
    DEFAULT_MODEL = "all-MiniLM-L6-v2"
    INCIDENT_COLLECTION = "incident_history"
    CONFIG_COLLECTION = "config_history"
    _shared_embedding_model = None
    _shared_embedding_model_name = None
    _hf_silenced = False
    
    def __init__(
        self,
        persist_directory: str = "data/control_plane/chroma_db",
        embedding_model: str = DEFAULT_MODEL,
        cache_embeddings: bool = True,
        cache_size: int = 10000
    ):
        """
        Initialize the knowledge base.
        
        Args:
            persist_directory: Directory for ChromaDB persistence
            embedding_model: Sentence-transformer model for embeddings
            cache_embeddings: Whether to cache embeddings
            cache_size: Maximum cache size
        """
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        if not KnowledgeBase._hf_silenced:
            os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            os.environ.setdefault("DISABLE_TELEMETRY", "1")
            hf_logging.set_verbosity_error()
            hf_logging.disable_progress_bar()
            KnowledgeBase._hf_silenced = True
        
        if (
            KnowledgeBase._shared_embedding_model is None
            or KnowledgeBase._shared_embedding_model_name != embedding_model
        ):
            logger.debug(f"Loading embedding model: {embedding_model}")
            KnowledgeBase._shared_embedding_model = SentenceTransformer(embedding_model)
            KnowledgeBase._shared_embedding_model_name = embedding_model
        else:
            logger.debug(f"Reusing cached embedding model: {embedding_model}")
        self._embedding_model = KnowledgeBase._shared_embedding_model
        
        self._cache = EmbeddingCache(cache_size) if cache_embeddings else None
        
        logger.debug(f"Initializing ChromaDB at: {self.persist_directory}")
        self._client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        self._incident_collection = self._client.get_or_create_collection(
            name=self.INCIDENT_COLLECTION,
            metadata={"description": "Historical security incidents"}
        )
        
        self._config_collection = self._client.get_or_create_collection(
            name=self.CONFIG_COLLECTION,
            metadata={"description": "Configuration change history"}
        )
        
        logger.info(
            f"Knowledge base initialized. Incidents: {self._incident_collection.count()}, Config changes: {self._config_collection.count()}"
        )
    
    def _generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for text with caching.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector as list of floats
        """
        if self._cache:
            cached = self._cache.get(text)
            if cached is not None:
                return cached
        
        embedding = self._embedding_model.encode(text, show_progress_bar=False).tolist()
        
        if self._cache:
            self._cache.put(text, embedding)
        
        return embedding
    
    def _generate_id(self, text: str, prefix: str = "") -> str:
        """Generate unique ID for document."""
        timestamp = datetime.now().isoformat()
        content_hash = hashlib.md5(f"{text}{timestamp}".encode()).hexdigest()[:12]
        return f"{prefix}{content_hash}"
    
    def add_incident(self, incident: Dict[str, Any]) -> str:
        """
        Add a security incident to the knowledge base.
        
        Args:
            incident: Dictionary with incident data
            
        Returns:
            ID of the stored incident
        """
        try:
            record = IncidentRecord(
                timestamp=incident.get("timestamp", datetime.now().isoformat()),
                pattern_type=incident.get("pattern_type", "unknown"),
                source_ip=incident.get("source_ip", ""),
                action_taken=incident.get("action_taken", ""),
                outcome=incident.get("outcome", ""),
                llm_reasoning=incident.get("llm_reasoning", ""),
                severity=incident.get("severity", 0),
                attack_type=incident.get("attack_type", ""),
                confidence=incident.get("confidence", 0.0),
                affected_flows=incident.get("affected_flows", 0),
                response_time_ms=incident.get("response_time_ms", 0.0),
                additional_context=incident.get("additional_context", {})
            )
            
            document = record.to_document()
            embedding = self._generate_embedding(document)
            
            doc_id = self._generate_id(document, prefix="inc_")
            
            self._incident_collection.add(
                ids=[doc_id],
                documents=[document],
                embeddings=[embedding],
                metadatas=[record.to_metadata()]
            )
            
            logger.info(f"Added incident {doc_id}: {record.pattern_type}")
            return doc_id
            
        except Exception as e:
            logger.error(f"Failed to add incident: {e}")
            raise
    
    def query_similar_incidents(
        self,
        situation_description: str,
        k: int = 5,
        min_similarity: float = 0.0
    ) -> List[SimilarIncident]:
        """
        Query for similar past incidents using semantic search.
        
        Args:
            situation_description: Description of current situation
            k: Number of results to return
            min_similarity: Minimum similarity threshold (0-1)
            
        Returns:
            List of similar incidents with similarity scores
        """
        try:
            if self._incident_collection.count() == 0:
                logger.info("No incidents in knowledge base yet")
                return []
            
            query_embedding = self._generate_embedding(situation_description)
            
            results = self._incident_collection.query(
                query_embeddings=[query_embedding],
                n_results=min(k, self._incident_collection.count()),
                include=["documents", "metadatas", "distances"]
            )
            
            similar_incidents = []
            
            if results and results['ids'] and results['ids'][0]:
                for i, doc_id in enumerate(results['ids'][0]):
                    metadata = results['metadatas'][0][i] if results['metadatas'] else {}
                    distance = results['distances'][0][i] if results['distances'] else 1.0
                    
                    similarity = 1.0 / (1.0 + distance)
                    
                    if similarity < min_similarity:
                        continue
                    
                    additional_context = {}
                    if metadata.get("additional_context_json"):
                        try:
                            additional_context = json.loads(metadata["additional_context_json"])
                        except json.JSONDecodeError:
                            pass
                    
                    incident = IncidentRecord(
                        timestamp=metadata.get("timestamp", ""),
                        pattern_type=metadata.get("pattern_type", ""),
                        source_ip=metadata.get("source_ip", ""),
                        action_taken=metadata.get("action_taken", ""),
                        outcome=metadata.get("outcome", ""),
                        llm_reasoning=metadata.get("llm_reasoning", ""),
                        severity=metadata.get("severity", 0),
                        attack_type=metadata.get("attack_type", ""),
                        confidence=metadata.get("confidence", 0.0),
                        affected_flows=metadata.get("affected_flows", 0),
                        response_time_ms=metadata.get("response_time_ms", 0.0),
                        additional_context=additional_context
                    )
                    
                    similar_incidents.append(SimilarIncident(
                        incident=incident,
                        similarity_score=similarity,
                        distance=distance
                    ))
            
            logger.info(
                f"Found {len(similar_incidents)} similar incidents "
                f"for query: {situation_description[:50]}..."
            )
            
            return similar_incidents
            
        except Exception as e:
            logger.error(f"Failed to query similar incidents: {e}")
            return []
    
    def add_config_change(self, config_change: Dict[str, Any]) -> str:
        """
        Add a configuration change to the knowledge base.
        
        Args:
            config_change: Dictionary with config change data
            
        Returns:
            ID of the stored config change
        """
        try:
            record = ConfigChangeRecord(
                timestamp=config_change.get("timestamp", datetime.now().isoformat()),
                parameter_changed=config_change.get("parameter_changed", ""),
                old_value=str(config_change.get("old_value", "")),
                new_value=str(config_change.get("new_value", "")),
                reason=config_change.get("reason", ""),
                impact_observed=config_change.get("impact_observed", ""),
                triggered_by=config_change.get("triggered_by", ""),
                success=config_change.get("success", True),
                rollback_performed=config_change.get("rollback_performed", False),
                metrics_before=config_change.get("metrics_before", {}),
                metrics_after=config_change.get("metrics_after", {})
            )
            
            document = record.to_document()
            embedding = self._generate_embedding(document)
            
            doc_id = self._generate_id(document, prefix="cfg_")
            
            self._config_collection.add(
                ids=[doc_id],
                documents=[document],
                embeddings=[embedding],
                metadatas=[record.to_metadata()]
            )
            
            logger.info(f"Added config change {doc_id}: {record.parameter_changed}")
            return doc_id
            
        except Exception as e:
            logger.error(f"Failed to add config change: {e}")
            raise
    
    def get_config_trends(
        self,
        parameter_name: Optional[str] = None,
        limit: int = 100
    ) -> Dict[str, Any]:
        """
        Analyze configuration change trends to determine what values work best.
        
        Args:
            parameter_name: Specific parameter to analyze (None for all)
            limit: Maximum number of records to analyze
            
        Returns:
            Dictionary with trend analysis results
        """
        try:
            count = self._config_collection.count()
            if count == 0:
                return {"message": "No configuration history available"}
            
            results = self._config_collection.get(
                limit=min(limit, count),
                include=["documents", "metadatas"]
            )
            
            parameter_stats: Dict[str, Dict] = {}
            successful_changes = []
            failed_changes = []
            rollbacks = []
            
            if results and results['metadatas']:
                for metadata in results['metadatas']:
                    param = metadata.get("parameter_changed", "")
                    
                    if parameter_name and param != parameter_name:
                        continue
                    
                    if param not in parameter_stats:
                        parameter_stats[param] = {
                            "changes": 0,
                            "successes": 0,
                            "failures": 0,
                            "rollbacks": 0,
                            "values_tried": set(),
                            "successful_values": []
                        }
                    
                    stats = parameter_stats[param]
                    stats["changes"] += 1
                    stats["values_tried"].add(str(metadata.get("new_value", "")))
                    
                    if metadata.get("success", True):
                        stats["successes"] += 1
                        successful_changes.append(metadata)
                        stats["successful_values"].append(metadata.get("new_value"))
                    else:
                        stats["failures"] += 1
                        failed_changes.append(metadata)
                    
                    if metadata.get("rollback_performed", False):
                        stats["rollbacks"] += 1
                        rollbacks.append(metadata)
            
            for param, stats in parameter_stats.items():
                stats["values_tried"] = list(stats["values_tried"])
                
                if stats["changes"] > 0:
                    stats["success_rate"] = stats["successes"] / stats["changes"]
                else:
                    stats["success_rate"] = 0.0
            
            best_values = {}
            for param, stats in parameter_stats.items():
                if stats["successful_values"]:
                    value_counts = {}
                    for v in stats["successful_values"]:
                        v_str = str(v)
                        value_counts[v_str] = value_counts.get(v_str, 0) + 1
                    
                    best_value = max(value_counts, key=value_counts.get)
                    best_values[param] = {
                        "value": best_value,
                        "frequency": value_counts[best_value]
                    }
            
            return {
                "total_changes": sum(s["changes"] for s in parameter_stats.values()),
                "total_successes": len(successful_changes),
                "total_failures": len(failed_changes),
                "total_rollbacks": len(rollbacks),
                "parameter_stats": parameter_stats,
                "best_values": best_values,
                "recent_changes": [
                    {
                        "parameter": m.get("parameter_changed"),
                        "old_value": m.get("old_value"),
                        "new_value": m.get("new_value"),
                        "success": m.get("success"),
                        "timestamp": m.get("timestamp")
                    }
                    for m in results['metadatas'][:10]
                ] if results and results['metadatas'] else []
            }
            
        except Exception as e:
            logger.error(f"Failed to analyze config trends: {e}")
            return {"error": str(e)}
    
    def query_similar_configs(
        self,
        situation_description: str,
        k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Query for similar configuration changes.
        
        Args:
            situation_description: Description of current situation
            k: Number of results to return
            
        Returns:
            List of similar configuration changes
        """
        try:
            if self._config_collection.count() == 0:
                return []
            
            query_embedding = self._generate_embedding(situation_description)
            
            results = self._config_collection.query(
                query_embeddings=[query_embedding],
                n_results=min(k, self._config_collection.count()),
                include=["documents", "metadatas", "distances"]
            )
            
            similar_configs = []
            if results and results['ids'] and results['ids'][0]:
                for i, doc_id in enumerate(results['ids'][0]):
                    metadata = results['metadatas'][0][i] if results['metadatas'] else {}
                    distance = results['distances'][0][i] if results['distances'] else 1.0
                    
                    similar_configs.append({
                        "id": doc_id,
                        "metadata": metadata,
                        "distance": distance,
                        "similarity": 1.0 / (1.0 + distance)
                    })
            
            return similar_configs
            
        except Exception as e:
            logger.error(f"Failed to query similar configs: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get knowledge base statistics."""
        stats = {
            "incident_count": self._incident_collection.count(),
            "config_count": self._config_collection.count(),
            "persist_directory": str(self.persist_directory)
        }
        
        if self._cache:
            stats["cache_stats"] = self._cache.stats()
        
        return stats
    
    def clear(self, collection: Optional[str] = None) -> None:
        """
        Clear knowledge base collections.
        
        Args:
            collection: Specific collection to clear (None for all)
        """
        try:
            if collection is None or collection == self.INCIDENT_COLLECTION:
                self._client.delete_collection(self.INCIDENT_COLLECTION)
                self._incident_collection = self._client.get_or_create_collection(
                    name=self.INCIDENT_COLLECTION,
                    metadata={"description": "Historical security incidents"}
                )
                logger.info("Cleared incident collection")
            
            if collection is None or collection == self.CONFIG_COLLECTION:
                self._client.delete_collection(self.CONFIG_COLLECTION)
                self._config_collection = self._client.get_or_create_collection(
                    name=self.CONFIG_COLLECTION,
                    metadata={"description": "Configuration change history"}
                )
                logger.info("Cleared config collection")
                
        except Exception as e:
            logger.error(f"Failed to clear collections: {e}")
            raise
