"""FastAPI application entrypoint for NeuroQuery."""

from contextlib import asynccontextmanager
from typing import AsyncGenerator
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.router import api_router
from app.core.config import settings
from app.core.logging import logger, setup_logging
from app.db.session import engine


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan context manager for startup and shutdown hooks."""
    # Startup actions
    setup_logging()
    logger.info("Initializing %s v%s in [%s] mode...", settings.APP_NAME, settings.APP_VERSION, settings.APP_ENV)
    logger.info("Database Target: %s", settings.sanitized_database_url)
    logger.info("Allowed CORS Origins: %s", settings.BACKEND_CORS_ORIGINS)

    # Configure PyTorch CPU threading limits centrally and transparently
    from app.core.torch_threads import configure_pytorch_threads
    thread_diag = configure_pytorch_threads()
    logger.info(
        "PyTorch CPU Threading initialized: requested [intra=%d, inter=%d], applied [intra=%s, inter=%s] (inter_applied=%s)",
        thread_diag.requested_cpu_threads,
        thread_diag.requested_interop_threads,
        thread_diag.applied_cpu_threads,
        thread_diag.applied_interop_threads,
        thread_diag.interop_success,
    )

    yield

    # Shutdown actions
    logger.info("Shutting down %s, releasing connection pool...", settings.APP_NAME)
    engine.dispose()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="End-to-end NLP-powered document intelligence platform.",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# Configure CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.BACKEND_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


from fastapi.encoders import jsonable_encoder

# Standardized error handling
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    logger.warning("Validation error on %s: %s", request.url.path, exc.errors())
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Validation Error",
            "message": "The request payload or parameters failed validation.",
            "details": jsonable_encoder(exc.errors()),
        },
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled error processing request to %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal Server Error",
            "message": "An unexpected error occurred while processing the request.",
        },
    )


# Root landing endpoint
@app.get("/", tags=["Root"])
def root() -> dict[str, str]:
    """Root redirect and service descriptor."""
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs_url": "/docs",
        "api_v1_url": settings.API_V1_STR,
    }


# Mount versioned API
app.include_router(api_router, prefix=settings.API_V1_STR)
