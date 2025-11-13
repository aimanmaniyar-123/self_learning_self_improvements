from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, Optional
from celery.result import AsyncResult

from training_tasks import train_model, evaluate_model, retrain_model

router = APIRouter()


class TrainingRequest(BaseModel):
    """Request model for training"""
    agent_id: str
    training_type: str = "incremental"
    epochs: int = 10
    batch_size: int = 32
    config: Optional[Dict[str, Any]] = None


@router.post("/trigger")
async def trigger_training(request: TrainingRequest):
    """Trigger model training"""
    
    training_config = {
        "epochs": request.epochs,
        "batch_size": request.batch_size,
        **(request.config or {})
    }
    
    # Submit training task to Celery
    task = train_model.delay(request.agent_id, training_config)
    
    return {
        "task_id": task.id,
        "agent_id": request.agent_id,
        "status": "training_started",
        "training_type": request.training_type
    }


@router.get("/status/{task_id}")
async def get_training_status(task_id: str):
    """Get training task status"""
    
    task_result = AsyncResult(task_id)
    
    if task_result.state == 'PENDING':
        response = {
            "task_id": task_id,
            "status": "pending",
            "progress": 0
        }
    elif task_result.state == 'PROGRESS':
        response = {
            "task_id": task_id,
            "status": "in_progress",
            "progress": task_result.info.get('progress', 0),
            "current_epoch": task_result.info.get('epoch', 0)
        }
    elif task_result.state == 'SUCCESS':
        response = {
            "task_id": task_id,
            "status": "completed",
            "progress": 100,
            "result": task_result.result
        }
    elif task_result.state == 'FAILURE':
        response = {
            "task_id": task_id,
            "status": "failed",
            "error": str(task_result.info)
        }
    else:
        response = {
            "task_id": task_id,
            "status": task_result.state.lower()
        }
    
    return response


@router.post("/evaluate")
async def trigger_evaluation(agent_id: str):
    """Trigger model evaluation"""
    
    task = evaluate_model.delay(agent_id, {})
    
    return {
        "task_id": task.id,
        "agent_id": agent_id,
        "status": "evaluation_started"
    }


@router.post("/retrain")
async def trigger_retraining(agent_id: str, reason: str = "performance_degradation"):
    """Trigger model retraining"""
    
    task = retrain_model.delay(agent_id, reason)
    
    return {
        "task_id": task.id,
        "agent_id": agent_id,
        "status": "retraining_scheduled",
        "reason": reason
    }