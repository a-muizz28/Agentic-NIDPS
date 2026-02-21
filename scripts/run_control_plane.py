#!/usr/bin/env python3
"""Control Plane Agent entry point."""

import os
import sys
import argparse
import logging
import signal
from datetime import datetime
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.live import Live
from rich.text import Text

from src.control_plane.agent import ControlPlaneAgent, AgentConfig
from src.control_plane.llm_engine import LLMEngine

# Initialize Rich console
console = Console()


def setup_logging(verbose: bool = False, log_file: str = None) -> None:
    """Configure logging with Rich handler."""
    level = logging.DEBUG if verbose else logging.INFO
    
    handlers = [
        RichHandler(
            console=console,
            rich_tracebacks=True,
            tracebacks_show_locals=verbose
        )
    ]
    
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=handlers
    )
    
    # Reduce noise from third-party libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)


def check_ollama_connection(base_url: str = "http://localhost:11434") -> bool:
    """Check if Ollama is running and accessible."""
    console.print("\n[bold blue]Checking Ollama Connection...[/bold blue]\n")
    
    # Check health
    is_healthy, message = LLMEngine.check_ollama_available(base_url)
    
    if is_healthy:
        console.print(f"[green]✓[/green] {message}")
        
        # List available models
        models = LLMEngine.list_available_models(base_url)
        
        if models:
            table = Table(title="Available Models")
            table.add_column("Model", style="cyan")
            table.add_column("Size", style="green")
            table.add_column("Modified", style="yellow")
            
            for model in models:
                size_gb = model.get("size", 0) / (1024 ** 3)
                table.add_row(
                    model.get("name", "unknown"),
                    f"{size_gb:.2f} GB",
                    model.get("modified_at", "")[:10]
                )
            
            console.print(table)
            
            # Check for recommended models
            model_names = [m.get("name", "") for m in models]
            recommended = ["llama3.2:1b"]
            
            has_recommended = any(r in model_names for r in recommended)
            
            if has_recommended:
                console.print("\n[green]✓[/green] Recommended model available")
            else:
                console.print("\n[yellow]![/yellow] Consider pulling llama3.2:1b:")
                console.print("  [dim]ollama pull llama3.2:1b[/dim]")
        else:
            console.print("[yellow]![/yellow] No models found")
            console.print("  Pull a model: [dim]ollama pull llama3.2:1b[/dim]")
        
        return True
    else:
        console.print("[red]✗[/red] Ollama is not running")
        console.print("\nTo start Ollama:")
        console.print("  1. Install: [dim]https://ollama.ai/download[/dim]")
        console.print("  2. Run: [dim]ollama serve[/dim]")
        console.print("  3. Pull model: [dim]ollama pull llama3.2:1b[/dim]")
        return False


def display_startup_banner(config: AgentConfig, dry_run: bool) -> None:
    """Display startup information."""
    banner = Panel(
        Text.from_markup(
            "[bold cyan]Agentic Firewall IDS[/bold cyan]\n"
            "[dim]LLM-Powered Control Plane Agent[/dim]\n\n"
            f"Model: [green]{config.llm_model}[/green]\n"
            f"Analysis Interval: [yellow]{config.analysis_interval_seconds}s[/yellow]\n"
            f"Lookback Window: [yellow]{config.lookback_window_seconds}s[/yellow]\n"
            f"Mode: [{'red' if dry_run else 'green'}]{'DRY RUN' if dry_run else 'LIVE'}[/{'red' if dry_run else 'green'}]"
        ),
        title="Control Plane Agent",
        border_style="blue"
    )
    console.print(banner)


def display_result_summary(result) -> None:
    """Display a summary of an analysis result."""
    # Determine color based on threat level
    threat_colors = {
        "NORMAL": "green",
        "LOW": "cyan",
        "MEDIUM": "yellow",
        "HIGH": "red",
        "CRITICAL": "bold red",
        "ERROR": "red"
    }
    color = threat_colors.get(result.threat_level, "white")
    
    # Build summary table
    table = Table(title=f"Cycle {result.cycle_number} Results", border_style=color)
    table.add_column("Metric", style="dim")
    table.add_column("Value")
    
    table.add_row("Timestamp", result.timestamp)
    table.add_row("Threat Level", f"[{color}]{result.threat_level}[/{color}]")
    table.add_row("Decision", result.decision)
    table.add_row("Alerts Analyzed", str(result.statistics.get("total_alerts", 0)))
    table.add_row("Similar Incidents", str(result.similar_incidents_count))
    table.add_row("Changes Applied", str(len(result.applied_changes)))
    table.add_row("Duration", f"{result.workflow_duration_ms:.0f}ms")
    
    if result.errors:
        table.add_row("Errors", f"[red]{len(result.errors)}[/red]")
    
    console.print(table)
    
    # Show key observations if available
    analysis = result.llm_reasoning.get("analysis", {})
    observations = analysis.get("key_observations", [])
    
    if observations:
        console.print("\n[dim]Key Observations:[/dim]")
        for obs in observations[:3]:
            console.print(f"  • {obs}")
    
    # Show applied changes
    if result.applied_changes:
        console.print("\n[dim]Changes Applied:[/dim]")
        for change in result.applied_changes[:3]:
            action = change.get("action_type", "unknown")
            param = change.get("parameter", "")
            console.print(f"  • [cyan]{action}[/cyan]: {param}")
    
    console.print()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="LLM-Powered Control Plane Agent for Agentic Firewall IDS"
    )
    parser.add_argument(
        "--config", "-c",
        default="configs/control_plane_config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--dry-run", "-d",
        action="store_true",
        help="Run without applying changes"
    )
    parser.add_argument(
        "--single", "-s",
        action="store_true",
        help="Run single analysis cycle and exit"
    )
    parser.add_argument(
        "--cycles", "-n",
        type=int,
        default=None,
        help="Number of cycles to run"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    parser.add_argument(
        "--check-ollama",
        action="store_true",
        help="Check Ollama connection and exit"
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override LLM model"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(verbose=args.verbose)
    logger = logging.getLogger(__name__)
    
    # Check Ollama only mode
    if args.check_ollama:
        config_path = Path(args.config)
        base_url = "http://localhost:11434"
        
        if config_path.exists():
            config = AgentConfig.from_yaml(str(config_path))
            base_url = config.ollama_base_url
        
        success = check_ollama_connection(base_url)
        sys.exit(0 if success else 1)
    
    # Load configuration (fail fast if missing)
    config_path = Path(args.config)
    if not config_path.exists():
        console.print(f"[red]Configuration file not found:[/red] {config_path}")
        console.print("[red]Start-up aborted. Provide a valid --config path.[/red]")
        sys.exit(1)

    logger.info(f"Loading configuration from {config_path}")
    config = AgentConfig.from_yaml(str(config_path))
    
    # Apply command-line overrides
    if args.model:
        config.llm_model = args.model
    
    # Check Ollama before starting
    if not check_ollama_connection(config.ollama_base_url):
        console.print("\n[red]Cannot start without Ollama. Exiting.[/red]")
        sys.exit(1)
    
    # Display startup banner
    display_startup_banner(config, args.dry_run)
    
    try:
        # Initialize agent
        console.print("\n[bold]Initializing Control Plane Agent...[/bold]")
        agent = ControlPlaneAgent(config=config)
        console.print("[green]✓[/green] Agent initialized\n")
        
        # Handle graceful shutdown
        def signal_handler(signum, frame):
            console.print("\n[yellow]Received shutdown signal...[/yellow]")
            agent.stop()
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        if args.single:
            # Single cycle mode
            console.print("[bold]Running single analysis cycle...[/bold]\n")
            result = agent.run_analysis(dry_run=args.dry_run)
            display_result_summary(result)
            
            # Generate explanation
            if result.threat_level not in ["NORMAL", "ERROR"]:
                console.print("[bold]Generating explanation...[/bold]\n")
                explanation = agent.explain_decision(result)
                console.print(Panel(explanation, title="Decision Explanation"))
            
        elif args.cycles:
            # Fixed number of cycles
            console.print(f"[bold]Running {args.cycles} analysis cycles...[/bold]\n")
            
            def on_result(result):
                display_result_summary(result)
            
            agent.continuous_run(max_cycles=args.cycles, on_result=on_result)
            
        else:
            # Continuous mode
            console.print("[bold]Starting continuous analysis...[/bold]")
            console.print("[dim]Press Ctrl+C to stop[/dim]\n")
            
            def on_result(result):
                display_result_summary(result)
            
            agent.continuous_run(on_result=on_result)
        
        # Display final status
        console.print("\n[bold]Final Status:[/bold]")
        status = agent.get_status()
        
        table = Table()
        table.add_column("Metric")
        table.add_column("Value")
        table.add_row("Cycles Completed", str(status["cycle_number"]))
        table.add_row("Knowledge Base Size", str(status["knowledge_base"].get("incident_count", 0)))
        table.add_row("LLM Calls", str(status["llm_engine"].get("total_calls", 0)))
        
        console.print(table)
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user[/yellow]")
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        if args.verbose:
            console.print_exception()
        sys.exit(1)
    
    console.print("\n[green]Control Plane Agent stopped.[/green]")


if __name__ == "__main__":
    main()
