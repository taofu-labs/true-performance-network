from typing import Optional
import requests
import typer
from rich.console import Console
from rich.panel import Panel
from cli.utils.config import load_competition_config, identity_dir
from cli.utils.context import get as get_ctx, current_block_safe
from competition.leader_config_client import get_active_competitions, get_competition_by_id

console = Console()


def status(
    coldkey: str = typer.Option(..., "--wallet", "-w", help="Bittensor wallet name"),
    hotkey_name: str = typer.Option("default", "--hotkey", help="Hotkey name"),
    competition_id: Optional[str] = typer.Option(None, "--competition", "-c", help="Competition ID (e.g. tpn-001)"),
):
    """Show your current submission status."""
    ctx = get_ctx()

    if competition_id is not None and get_competition_by_id(ctx.leader_url, competition_id) is None:
        console.print(f"[red]Competition '{competition_id}' not found.[/red]")
        raise typer.Exit(1)

    current_block = current_block_safe(ctx)

    active_specs = get_active_competitions(base_url=ctx.leader_url, current_block=current_block)
    lines = [
        f"[dim]Wallet:[/dim]        {coldkey} / {hotkey_name}",
        f"[dim]Current block:[/dim] {current_block}",
    ]

    for spec in active_specs:
        lines.append(f"[dim]Live:[/dim]          {spec.name} ([dim]{spec.id} v{spec.version}[/dim])")

    lines.append("")

    # Determine which competition config(s) to show
    target_id = competition_id or (active_specs[0].id if active_specs else None)
    if target_id:
        cfg = load_competition_config(coldkey, hotkey_name, target_id)
        if cfg:
            runs_display = ", ".join(f"{r['b']}:{r['r']}" for r in (cfg.get("runs") or []))
            lines += [
                f"[bold]Submission ({target_id}):[/bold]",
                f"  Repo:         [cyan]{cfg.get('repository', 'none')}[/cyan]",
                f"  File:         [dim]{cfg.get('file', 'none')}[/dim]",
                f"  Runs:         {runs_display or 'none'}",
            ]
            if cfg.get("submission_id"):
                lines.append(f"  Status:       {_submission_status(ctx.leader_url, cfg['submission_id'])}")
        else:
            lines += [
                f"[yellow]No config found for competition {target_id}.[/yellow]",
                f"[dim]Config path: {identity_dir(coldkey, hotkey_name) / (target_id + '.json')}[/dim]",
            ]
    else:
        lines += [
            "[yellow]No active competition found.[/yellow]",
            "Pass [green]--competition <id>[/green] to see a specific competition's state.",
        ]

    console.print(Panel("\n".join(lines), title="TPN Status", border_style="cyan"))


def _submission_status(leader_url: str, submission_id: int) -> str:
    try:
        resp = requests.get(f"{leader_url}/v1/submissions/{submission_id}", timeout=10)
        resp.raise_for_status()
        row = resp.json()
    except (requests.RequestException, ValueError) as e:
        return f"[yellow]unknown, leader unreachable ({e})[/yellow]"
    reason = f": {row['failure_reason']}" if row.get("failure_reason") else ""
    return f"#{submission_id} {row.get('status', 'unknown')}{reason}"
