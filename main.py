from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, validator
from typing import Dict, List, Optional, Any
import logging
import time
from datetime import datetime

from services.ai_grading import grade_essay
from services.plagiarism import check_plagiarism

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="CHECKmate AI Grading API",
    description="Enterprise-grade AI-powered grading system for student submissions",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:8080",
        "http://127.0.0.1:8080"
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    max_age=3600,
)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all requests with timing information"""
    start_time = time.time()
    request_id = f"{datetime.now().strftime('%Y%m%d%H%M%S')}-{id(request)}"
    
    logger.info(f"Request ID: {request_id} | Method: {request.method} | Path: {request.url.path}")
    
    try:
        response = await call_next(request)
        
        process_time = time.time() - start_time
        response.headers["X-Process-Time"] = str(process_time)
        response.headers["X-Request-ID"] = request_id
        
        logger.info(f"Request ID: {request_id} | Status: {response.status_code} | Time: {process_time:.3f}s")
        
        return response
    except Exception as e:
        logger.error(f"Request ID: {request_id} | Error: {str(e)}")
        raise

class RubricCriterion(BaseModel):
    max_points: int = Field(..., gt=0, le=100, description="Maximum points for this criterion")
    min_words: Optional[int] = Field(None, ge=0, description="Minimum word count required")
    
    @validator('max_points')
    def validate_max_points(cls, v):
        if v <= 0:
            raise ValueError('max_points must be positive')
        return v

class GradingRequest(BaseModel):
    content: str = Field(..., min_length=10, max_length=50000, description="Essay content to grade")
    student_id: str = Field(..., min_length=1, max_length=100, description="Student identifier")
    assignment_id: str = Field(..., min_length=1, max_length=100, description="Assignment identifier")
    rubric: Dict[str, RubricCriterion] = Field(..., description="Grading rubric criteria")
    assignment_type: str = Field(default="essay", description="Type of assignment")
    
    @validator('content')
    def validate_content(cls, v):
        if not v or not v.strip():
            raise ValueError('Content cannot be empty')
        if len(v.strip()) < 10:
            raise ValueError('Content too short. Minimum 10 characters required')
        return v.strip()
    
    @validator('rubric')
    def validate_rubric(cls, v):
        if not v:
            raise ValueError('Rubric cannot be empty')
        total_points = sum(criterion.max_points for criterion in v.values())
        if total_points <= 0:
            raise ValueError('Total rubric points must be greater than 0')
        return v

class CriteriaScore(BaseModel):
    score: float = Field(..., ge=0, description="Score achieved")
    max_score: int = Field(..., gt=0, description="Maximum possible score")
    feedback: str = Field(..., description="Detailed feedback")

class PlagiarismResult(BaseModel):
    similarity_score: float = Field(..., ge=0, le=100, description="Similarity percentage")
    is_suspicious: bool = Field(..., description="Whether plagiarism is suspected")
    suspicious_segments: List[str] = Field(default=[], description="Flagged text segments")
    matched_sources: List[str] = Field(default=[], description="Potential source matches")

class GradingResponse(BaseModel):
    success: bool
    total_score: float = Field(..., ge=0, le=100)
    criteria_scores: Dict[str, Any]
    feedback: str
    strengths: List[str] = Field(default=[])
    improvements: List[str] = Field(default=[])
    plagiarism_result: PlagiarismResult
    confidence: float = Field(..., ge=0, le=1)
    metadata: Optional[Dict[str, Any]] = None

class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    timestamp: str
    uptime: Optional[float] = None

class ErrorResponse(BaseModel):
    error: str
    detail: str
    timestamp: str
    request_id: Optional[str] = None

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle validation errors with detailed information"""
    logger.error(f"Validation error: {exc.errors()}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Validation Error",
            "detail": exc.errors(),
            "timestamp": datetime.now().isoformat()
        }
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions"""
    logger.error(f"HTTP error: {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": "Request Error",
            "detail": exc.detail,
            "timestamp": datetime.now().isoformat()
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected errors"""
    logger.error(f"Unexpected error: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal Server Error",
            "detail": "An unexpected error occurred. Please try again later.",
            "timestamp": datetime.now().isoformat()
        }
    )

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Comprehensive health check endpoint
    
    Returns system status and metadata
    """
    return {
        "status": "healthy",
        "service": "CHECKmate AI Grading API",
        "version": "2.0.0",
        "timestamp": datetime.now().isoformat(),
        "uptime": time.process_time()
    }

@app.post("/api/grade-submission", response_model=GradingResponse, tags=["Grading"])
async def grade_submission(request: GradingRequest):
    """
    Grade a single submission using advanced AI algorithms
    
    Args:
        request: GradingRequest containing content, rubric, and metadata
        
    Returns:
        GradingResponse with comprehensive scores, feedback, and plagiarism analysis
        
    Raises:
        HTTPException: If validation fails or processing errors occur
    """
    start_time = time.time()
    
    try:
        logger.info(f"Processing grading request | Student: {request.student_id} | Assignment: {request.assignment_id}")
        logger.info(f"Content length: {len(request.content)} chars | Type: {request.assignment_type}")
        
        if len(request.rubric) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Rubric must contain at least one criterion"
            )
        
        logger.info("Starting AI grading process...")
        grading_result = grade_essay(
            content=request.content,
            rubric=request.rubric,
            assignment_type=request.assignment_type
        )
        
        logger.info("Running plagiarism detection...")
        plagiarism_result = check_plagiarism(request.content)
        
        processing_time = time.time() - start_time
        
        response = GradingResponse(
            success=True,
            total_score=grading_result["total_score"],
            criteria_scores=grading_result["criteria_scores"],
            feedback=grading_result["feedback"],
            strengths=grading_result.get("strengths", []),
            improvements=grading_result.get("improvements", []),
            plagiarism_result=PlagiarismResult(**plagiarism_result),
            confidence=grading_result.get("confidence", 0.85),
            metadata={
                "processing_time": round(processing_time, 3),
                "word_count": grading_result.get("word_count", 0),
                "timestamp": datetime.now().isoformat(),
                "assignment_type": request.assignment_type
            }
        )
        
        logger.info(f"Grading completed | Score: {response.total_score}% | Time: {processing_time:.3f}s")
        return response
        
    except ValueError as e:
        logger.error(f"Validation error in grading: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Error in grading process: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing grading request: {str(e)}"
        )

@app.post("/api/batch-grade", tags=["Grading"])
async def batch_grade_submissions(requests: List[GradingRequest]):
    """
    Grade multiple submissions in batch with concurrent processing
    
    Args:
        requests: List of GradingRequest objects
        
    Returns:
        Dictionary with detailed results for each submission
    """
    start_time = time.time()
    
    try:
        logger.info(f"Starting batch grading | Total submissions: {len(requests)}")
        
        if len(requests) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Batch request must contain at least one submission"
            )
        
        if len(requests) > 50:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Batch size cannot exceed 50 submissions"
            )
        
        results = []
        success_count = 0
        error_count = 0
        
        for idx, request in enumerate(requests):
            try:
                logger.info(f"Processing batch item {idx + 1}/{len(requests)}")
                result = await grade_submission(request)
                results.append({
                    "index": idx,
                    "student_id": request.student_id,
                    "assignment_id": request.assignment_id,
                    "success": True,
                    "result": result
                })
                success_count += 1
            except Exception as e:
                logger.error(f"Error in batch item {idx}: {str(e)}")
                results.append({
                    "index": idx,
                    "student_id": request.student_id,
                    "assignment_id": request.assignment_id,
                    "success": False,
                    "error": str(e)
                })
                error_count += 1
        
        processing_time = time.time() - start_time
        
        logger.info(f"Batch grading completed | Success: {success_count} | Errors: {error_count} | Time: {processing_time:.3f}s")
        
        return {
            "success": True,
            "total": len(requests),
            "processed": len(results),
            "successful": success_count,
            "failed": error_count,
            "results": results,
            "metadata": {
                "processing_time": round(processing_time, 3),
                "timestamp": datetime.now().isoformat()
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch grading error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch grading failed: {str(e)}"
        )

@app.get("/", tags=["System"])
async def root():
    """
    Root endpoint with API information and quick links
    """
    return {
        "message": "CHECKmate AI Grading API",
        "version": "2.0.0",
        "status": "online",
        "endpoints": {
            "docs": "/docs",
            "redoc": "/redoc",
            "health": "/health",
            "grading": "/api/grade-submission",
            "batch": "/api/batch-grade"
        },
        "timestamp": datetime.now().isoformat()
    }

@app.get("/api/stats", tags=["System"])
async def get_stats():
    """Get API usage statistics"""
    return {
        "status": "operational",
        "version": "2.0.0",
        "features": {
            "ai_grading": True,
            "plagiarism_detection": True,
            "batch_processing": True,
            "real_time_analysis": True
        },
        "limits": {
            "max_content_length": 50000,
            "max_batch_size": 50,
            "request_timeout": 30
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
        access_log=True
    )