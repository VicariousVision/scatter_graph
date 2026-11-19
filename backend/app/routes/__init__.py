from fastapi import APIRouter

from . import ask, conversations, documents, graph, health

api_router = APIRouter(prefix="/api")
api_router.include_router(health.router)
api_router.include_router(documents.router)
api_router.include_router(graph.router)
api_router.include_router(conversations.router)
api_router.include_router(ask.router)
