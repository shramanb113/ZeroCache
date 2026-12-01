use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand, ValueEnum};
use zerocache_migrate::scan::{render_markdown, scan_path};
use zerocache_migrate::{plan, Db, MigrationSpec, PlanOptions, VectorType};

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
    /// Estimate cost and time and catch problems before spending anything. Read-only.
    Plan {
        #[command(flatten)]
        target: Target,
        /// Price per million tokens. Defaults to a built-in price for well-known models.
        #[arg(long)]
        price_per_million: Option<f64>,
        #[arg(long, default_value_t = 3000)]
        requests_per_minute: u32,
        #[arg(long, default_value_t = 1_000_000)]
        tokens_per_minute: u64,
        #[arg(long, default_value_t = 256)]
        batch_size: usize,
    },
}

#[derive(Args)]
struct Target {
    /// Postgres connection URL.
    #[arg(long, env = "ZEROCACHE_DATABASE_URL", hide_env_values = true)]
    database_url: String,
    #[arg(long, default_value = "public")]
    schema: String,
    #[arg(long)]
    table: String,
    #[arg(long, default_value = "id")]
    id_column: String,
    #[arg(long)]
    text_column: String,
    #[arg(long)]
    old_model: String,
    #[arg(long)]
    new_model: String,
    #[arg(long)]
    new_dims: u32,
    #[arg(long, value_enum, default_value = "halfvec")]
    new_type: Kind,
}

#[derive(Clone, Copy, ValueEnum)]
enum Kind {
    Vector,
    Halfvec,
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    Markdown,
    Json,
}

impl Target {
    fn spec(&self) -> MigrationSpec {
        MigrationSpec {
            schema: self.schema.clone(),
            table: self.table.clone(),
            id_column: self.id_column.clone(),
            text_column: self.text_column.clone(),
            old_model: self.old_model.clone(),
            new_model: self.new_model.clone(),
            new_dims: self.new_dims,
            new_type: match self.new_type {
                Kind::Vector => VectorType::Vector,
                Kind::Halfvec => VectorType::Halfvec,
            },
        }
    }
}

#[tokio::main]
async fn main() -> ExitCode {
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
            Err(e) => fail(e),
        },
        MigrateAction::Plan {
            target,
            price_per_million,
            requests_per_minute,
            tokens_per_minute,
            batch_size,
        } => {
            let opts = PlanOptions {
                price_per_million_tokens: price_per_million,
                requests_per_minute,
                tokens_per_minute,
                batch_size,
                ..PlanOptions::default()
            };
            let db = match Db::connect(&target.database_url).await {
                Ok(db) => db,
                Err(e) => return fail(e),
            };
            match plan(&db, &target.spec(), &opts).await {
                Ok(p) => {
                    print!("{}", p.render());
                    if p.has_errors() {
                        ExitCode::from(2)
                    } else {
                        ExitCode::SUCCESS
                    }
                }
                Err(e) => fail(e),
            }
        }
    }
}

fn fail(e: impl std::fmt::Display) -> ExitCode {
    eprintln!("error: {e}");
    ExitCode::FAILURE
}
