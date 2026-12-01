use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use zerocache_migrate::scan::{render_markdown, scan_path};

#[derive(Parser)]
#[command(name = "zerocache", about = "ZeroCache embedding migration tools")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Migrate {
        #[command(subcommand)]
        action: MigrateAction,
    },
}

#[derive(Subcommand)]
enum MigrateAction {
    /// Read-only scan of a repo for embedding-migration hazards.
    Scan {
        path: PathBuf,
        #[arg(long, value_enum, default_value = "markdown")]
        format: Format,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    Markdown,
    Json,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let Command::Migrate { action } = cli.command;
    match action {
        MigrateAction::Scan { path, format } => match scan_path(&path) {
            Ok(report) => {
                match format {
                    Format::Markdown => print!("{}", render_markdown(&report)),
                    Format::Json => println!(
                        "{}",
                        serde_json::to_string_pretty(&report).expect("report serializes")
                    ),
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
    }
}
