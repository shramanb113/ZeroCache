mod report;
mod rules;

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use serde::Serialize;
use walkdir::WalkDir;

pub use report::{render_markdown, Hazard};
pub use rules::{scan_text, Confidence, Finding, Kind};

const SKIP_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    "dist",
    "build",
    ".next",
    ".venv",
    "venv",
    "__pycache__",
    ".turbo",
    "vendor",
    ".cache",
];
const EXTENSIONS: &[&str] = &[
    "sql", "ts", "tsx", "js", "jsx", "mjs", "cjs", "py", "prisma",
];
const MAX_FILE_BYTES: u64 = 1_000_000;

#[derive(Debug, thiserror::Error)]
pub enum ScanError {
    #[error("path does not exist: {0}")]
    Missing(String),
}

#[derive(Serialize, Debug)]
pub struct ScanReport {
    pub root: String,
    pub files_scanned: usize,
    pub files_skipped: usize,
    pub findings: Vec<Finding>,
    pub hazards: Vec<Hazard>,
}

pub fn scan_path(root: &Path) -> Result<ScanReport, ScanError> {
    if !root.exists() {
        return Err(ScanError::Missing(root.display().to_string()));
    }
    let mut findings = Vec::new();
    let mut files = 0usize;
    let mut skipped = 0usize;

    let walker = WalkDir::new(root).into_iter().filter_entry(|e| {
        e.depth() == 0
            || !(e.file_type().is_dir()
                && SKIP_DIRS.contains(&e.file_name().to_string_lossy().as_ref()))
    });
    for entry in walker.filter_map(Result::ok) {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !EXTENSIONS.contains(&ext.as_str()) {
            continue;
        }
        if entry
            .metadata()
            .map(|m| m.len() > MAX_FILE_BYTES)
            .unwrap_or(true)
        {
            skipped += 1;
            continue;
        }
        let Ok(content) = fs::read_to_string(path) else {
            skipped += 1;
            continue;
        };
        files += 1;
        let rel = path
            .strip_prefix(root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        findings.extend(scan_text(&rel, &content));
    }

    let hazards = report::derive_hazards(&findings);
    Ok(ScanReport {
        root: root.display().to_string(),
        files_scanned: files,
        files_skipped: skipped,
        findings,
        hazards,
    })
}

pub fn distinct_models(findings: &[Finding]) -> BTreeSet<String> {
    findings
        .iter()
        .filter(|f| f.kind == Kind::ModelRef && f.confidence != Confidence::Verify)
        .filter_map(|f| f.model.as_ref().map(|m| m.to_ascii_lowercase()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str, files: &[(&str, &str)]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("zc-scan-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for (p, c) in files {
            let full = dir.join(p);
            fs::create_dir_all(full.parent().unwrap()).unwrap();
            fs::write(full, c).unwrap();
        }
        dir
    }

    #[test]
    fn scans_files_skips_ignored_dirs_and_unknown_extensions() {
        let dir = fixture(
            "walk",
            &[
                ("db/schema.sql", "embedding vector(1536)"),
                ("node_modules/x/a.sql", "embedding vector(768)"),
                ("README.md", "vector(1536)"),
            ],
        );
        let r = scan_path(&dir).unwrap();
        assert_eq!(r.files_scanned, 1);
        assert_eq!(r.findings.len(), 1);
        assert_eq!(r.findings[0].path, "db/schema.sql");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn unreadable_and_oversized_files_are_counted_as_skipped() {
        let dir = fixture("skip", &[("ok.sql", "e vector(1536)")]);
        fs::write(dir.join("bad.sql"), [0xff, 0xfe, 0x00, 0xd8]).unwrap();
        fs::write(dir.join("big.sql"), vec![b'a'; 1_000_001]).unwrap();
        let r = scan_path(&dir).unwrap();
        assert_eq!(r.files_scanned, 1);
        assert_eq!(r.files_skipped, 2);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn vector_typed_function_argument_alone_does_not_trigger_index_limit() {
        let dir = fixture(
            "arg",
            &[(
                "a.sql",
                "create table t (e halfvec(3072));\ncreate index on t using hnsw (e halfvec_cosine_ops);\ncreate function match_t (\n  q vector(3072)\n) returns setof t language sql as $$ select 1 $$;",
            )],
        );
        let r = scan_path(&dir).unwrap();
        assert!(
            r.hazards.iter().all(|h| h.id != "index-dimension-limit"),
            "{:#?}",
            r.hazards
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn halfvec_over_4000_dims_is_a_hazard() {
        let dir = fixture("h4k", &[("a.sql", "create table t (e halfvec(4096));")]);
        let r = scan_path(&dir).unwrap();
        assert!(r.hazards.iter().any(|h| h.id == "halfvec-dimension-limit"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn drizzle_only_schema_still_raises_index_limit() {
        let dir = fixture(
            "drz",
            &[(
                "src/schema.ts",
                "embedding: vector('embedding', { dimensions: 1536 }),\n(t) => [index('i').using('hnsw', t.embedding.op('vector_cosine_ops'))]",
            )],
        );
        let r = scan_path(&dir).unwrap();
        assert!(
            r.hazards.iter().any(|h| h.id == "index-dimension-limit"),
            "{:#?}",
            r.hazards
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn missing_path_is_an_error() {
        assert!(matches!(
            scan_path(Path::new("/definitely/not/here")),
            Err(ScanError::Missing(_))
        ));
    }

    #[test]
    fn typical_supabase_app_produces_the_core_hazards() {
        let dir = fixture(
            "app",
            &[
                (
                    "supabase/migrations/001.sql",
                    "create table documents (id bigserial primary key, content text, embedding vector(1536));\ncreate index on documents using hnsw (embedding vector_cosine_ops);\ncreate or replace function match_documents (\n  query_embedding vector(1536),\n  match_count int\n) returns setof documents language sql as $$ select 1 $$;",
                ),
                (
                    "src/embed.ts",
                    "const model = 'text-embedding-3-small';\nconst { data } = await supabase.rpc('match_documents', { query_embedding });",
                ),
            ],
        );
        let r = scan_path(&dir).unwrap();
        let ids: Vec<&str> = r.hazards.iter().map(|h| h.id).collect();
        assert!(ids.contains(&"index-dimension-limit"), "{ids:?}");
        assert!(ids.contains(&"dimension-hardcoded"), "{ids:?}");
        assert!(ids.contains(&"search-interface-must-change"), "{ids:?}");
        assert!(ids.contains(&"index-opclass-recreate"), "{ids:?}");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn symbolic_dimensions_are_not_counted_as_hardcoded() {
        let dir = fixture(
            "sym",
            &[(
                "a.py",
                "Column('e', Vector(VECTOR_DIM))\nq = bindparam('q', type_=Vector(VECTOR_DIM))",
            )],
        );
        let r = scan_path(&dir).unwrap();
        assert!(r.hazards.iter().all(|h| h.id != "dimension-hardcoded"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn halfvec_only_repo_has_no_index_limit_hazard() {
        let dir = fixture(
            "half",
            &[(
                "a.sql",
                "e halfvec(3072);\ncreate index on t using hnsw (e halfvec_cosine_ops);",
            )],
        );
        let r = scan_path(&dir).unwrap();
        assert!(!r.hazards.iter().any(|h| h.id == "index-dimension-limit"));
        let _ = fs::remove_dir_all(dir);
    }
}
