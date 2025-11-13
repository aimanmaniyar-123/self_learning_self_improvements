"""
FastAPI Main Application Entry Point
Self-Learning and Self-Evolving AI Agent
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import uvicorn

from config import get_settings
from routes import agent_routes, training_routes, performance_routes, evolution_routes
from infrastructure.database.postgres_client import init_database, close_database
from monitoring.logger import setup_logging

settings = get_settings()
logger = setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    logger.info("Starting Self-Evolving Agent System...")
    
    # Initialize database
    await init_database()
    logger.info("Database initialized successfully")
    
    # Initialize vector store
    from infrastructure.database.vector_db import init_vector_store
    await init_vector_store()
    logger.info("Vector store initialized successfully")
    
    yield
    
    # Cleanup
    logger.info("Shutting down Self-Evolving Agent System...")
    await close_database()
    logger.info("Shutdown complete")


app = FastAPI(
    title="Self-Evolving AI Agent API",
    description="Production-ready self-learning and self-evolving AI agent system",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Include routers
app.include_router(
    agent_routes.router,
    prefix="/api/agent",
    tags=["agent"]
)

app.include_router(
    training_routes.router,
    prefix="/api/training",
    tags=["training"]
)

app.include_router(
    performance_routes.router,
    prefix="/api/performance",
    tags=["performance"]
)

app.include_router(
    evolution_routes.router,
    prefix="/api/evolution",
    tags=["evolution"]
)


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Self-Evolving AI Agent API",
        "version": "1.0.0",
        "status": "operational",
        "docs": "/docs"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "database": "connected",
        "workers": "active"
    }


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Global HTTP exception handler"""
    logger.error(f"HTTP error: {exc.status_code} - {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "message": str(exc)
        }
    )


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info"
    )
