use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand, ValueEnum};
use zerocache_migrate::scan::{render_markdown, scan_path};
use zerocache_migrate::{
    backfill, describe_start, find_migration, plan, start, BackfillOpts, Db, MigrationSpec,
    PlanOptions, VectorType,
};
use zerocache_ports::EmbeddingProvider;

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
    /// Set up the zerocache schema and side table. A practice run unless you pass --yes.
    Start {
        #[command(flatten)]
        target: Target,
        #[arg(long)]
        yes: bool,
    },
    /// Copy your data to the new model. Safe to stop and restart. A practice run unless you pass --yes.
    Backfill {
        #[command(flatten)]
        target: Target,
        #[arg(long, value_enum, default_value = "openai")]
        provider: ProviderName,
        /// Use a different server for the provider, for example your own.
        #[arg(long)]
        base_url: Option<String>,
        /// The key for your embedding provider.
        #[arg(long, env = "ZEROCACHE_API_KEY", hide_env_values = true)]
        api_key: String,
        #[arg(long, default_value_t = 256)]
        batch_size: usize,
        /// Stay under your provider's limit. Requests sent per minute.
        #[arg(long, default_value_t = 3000)]
        requests_per_minute: u32,
        /// Stay under your provider's limit. Tokens sent per minute.
        #[arg(long, default_value_t = 1_000_000)]
        tokens_per_minute: u64,
        #[arg(long)]
        yes: bool,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum ProviderName {
    Openai,
    Gemini,
    Mistral,
}

impl ProviderName {
    fn build(self, base_url: Option<String>) -> Box<dyn EmbeddingProvider> {
        match self {
            ProviderName::Openai => Box::new(zerocache_adapters_openai::OpenAiProvider::new(
                base_url.unwrap_or_else(|| "https://api.openai.com".into()),
            )),
            ProviderName::Gemini => Box::new(zerocache_adapters_gemini::GeminiProvider::new(
                base_url.unwrap_or_else(|| "https://generativelanguage.googleapis.com".into()),
            )),
            ProviderName::Mistral => Box::new(zerocache_adapters_mistral::MistralProvider::new(
                base_url.unwrap_or_else(|| "https://api.mistral.ai".into()),
            )),
        }
    }
}

fn show_progress(done: u64) {
    eprintln!("copied {done} rows so far");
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
        MigrateAction::Start { target, yes } => {
            let spec = target.spec();
            if !yes {
                print!("{}", describe_start(&spec));
                return ExitCode::SUCCESS;
            }
            let db = match Db::connect(&target.database_url).await {
                Ok(db) => db,
                Err(e) => return fail(e),
            };
            match start(&db, &spec).await {
                Ok(id) => {
                    println!("Started migration {id}. Next: zerocache migrate backfill");
                    ExitCode::SUCCESS
                }
                Err(e) => fail(e),
            }
        }
        MigrateAction::Backfill {
            target,
            provider,
            base_url,
            api_key,
            batch_size,
            requests_per_minute,
            tokens_per_minute,
            yes,
        } => {
            let spec = target.spec();
            let db = match Db::connect(&target.database_url).await {
                Ok(db) => db,
                Err(e) => return fail(e),
            };
            let id = match find_migration(&db, &spec).await {
                Ok(Some(id)) => id,
                Ok(None) => {
                    return fail("no migration found for this table and model, run start first")
                }
                Err(e) => return fail(e),
            };
            if !yes {
                let opts = PlanOptions {
                    batch_size,
                    ..PlanOptions::default()
                };
                match plan(&db, &spec, &opts).await {
                    Ok(p) => {
                        print!("{}", p.render());
                        println!(
                            "
This is a practice run. Nothing was sent to the provider.
Run again with --yes to start copying. It is safe to stop and run it again."
                        );
                        return ExitCode::SUCCESS;
                    }
                    Err(e) => return fail(e),
                }
            }
            let opts = BackfillOpts {
                batch_size,
                progress: Some(show_progress),
                requests_per_minute,
                tokens_per_minute,
                ..BackfillOpts::default()
            };
            let provider = provider.build(base_url);
            match backfill(&db, id, provider.as_ref(), &api_key, &opts).await {
                Ok(r) => {
                    println!("Done. Copied {} rows.", r.rows_embedded);
                    ExitCode::SUCCESS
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
