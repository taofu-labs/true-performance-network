import typer
from rich.console import Console
from rich.panel import Panel
from common.models.competition import CompetitionType
from cli.utils.context import get as get_ctx, current_block_safe
from competition.leader_config_client import get_all_competitions, get_active_competitions

console = Console()


def competitions(
    all_: bool = typer.Option(False, "--all", "-a", help="Show all competitions, not just active"),
    refresh: bool = typer.Option(False, "--refresh", "-r", help="Force refresh from source"),
):
    """Show competitions from the TPN config source."""
    ctx = get_ctx()
    current_block = current_block_safe(ctx)

    if all_:
        specs = get_all_competitions(base_url=ctx.leader_url, force_refresh=refresh)
    else:
        specs = get_active_competitions(base_url=ctx.leader_url, current_block=current_block, force_refresh=refresh)

    if not specs:
        console.print("[yellow]No competitions found.[/yellow]")
        raise typer.Exit(0)

    for spec in specs:
        lines = [
            f"[bold cyan]{spec.name}[/bold cyan]  [dim](ID: {spec.id}, v{spec.version})[/dim]",
        ]
        if spec.model_repo:
            lines.append(f"[dim]Base model:[/dim]     {spec.model_repo}")
        lines += [
            f"[dim]Type:[/dim]           {spec.competition_type.value}",
            f"[dim]Status:[/dim]         {_status(spec, current_block, ctx.block_time)}",
            f"[dim]Start block:[/dim]    {spec.start_block}",
            f"[dim]End block:[/dim]      {spec.end_block or 'open-ended'}",
            f"[dim]Emission share:[/dim] {spec.emission_weight:.0%}, all to the king",
            f"[dim]To dethrone:[/dim]    at least {spec.min_improvement:.0%} better, more right after a big leap",
            "",
            "[bold]Benchmarks:[/bold]",
        ]
        for task in spec.benchmarks:
            lines.append(f"  {task.name:<14} min={task.min_score:.2f}")
        if spec.kl_corpus_id:
            lines += [
                "",
                "[bold]KL check:[/bold] required",
                f"  corpus         {spec.kl_corpus_id}",
            ] + ([
                f"  min score      {spec.min_kl_score} (exp(-KL P99) must reach it)",
            ] if spec.competition_type == CompetitionType.MEMORY_GATED and spec.min_kl_score is not None else [
                "  [dim]Divergence from the base model multiplies your lowest[/dim]",
                "  [dim]benchmark score. Without a verifiable run the multiplier[/dim]",
                "  [dim]is 0, and a candidate scoring 0 earns nothing.[/dim]",
            ])
        if spec.max_gpu_memory_kb:
            lines.append(f"\n[dim]GPU memory cap:[/dim] {spec.max_gpu_memory_kb:,} KB")
            lines.append("  [dim]Measured by the benchmark service while loading your[/dim]")
            lines.append("  [dim]model. Over the cap means no score.[/dim]")
        console.print(Panel("\n".join(lines), title="Competition", border_style="cyan"))


def _status(spec, block: int, block_time: float) -> str:
    if block < spec.start_block:
        blocks = spec.start_block - block
        return f"upcoming, starts in {blocks} blocks (~{int(blocks * block_time // 60)} min)"
    return "live" if spec.is_live(block) else "closed"
