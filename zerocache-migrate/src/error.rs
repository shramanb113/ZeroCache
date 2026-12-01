#[derive(Debug, thiserror::Error)]
pub enum MigrateError {
    #[error("database error: {0}")]
    Db(#[from] sqlx::Error),
    #[error("unsafe or invalid identifier: {0:?}")]
    InvalidIdentifier(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("unsupported id column type: {0}")]
    UnsupportedIdType(String),
    #[error("provider failed: {0}")]
    Provider(String),
    #[error("provider returned {got} vectors for {expected} texts")]
    CountMismatch { expected: usize, got: usize },
    #[error("provider returned a vector of {got} dimensions, expected {expected}")]
    DimMismatch { expected: usize, got: usize },
}
