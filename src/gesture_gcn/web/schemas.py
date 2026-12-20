"""Pydantic request and WebSocket frame schemas for the Web Studio API."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, FiniteFloat

from gesture_gcn.inference.custom_registry import PcActionBinding, SemanticActionBinding

HandSide = Literal["Left", "Right"]
HandPoints = Annotated[
    list[tuple[FiniteFloat, FiniteFloat, FiniteFloat]], Field(min_length=21, max_length=21)
]
LatencyMs = Annotated[float, Field(ge=0.0, le=60000.0, allow_inf_nan=False)]


class ReplayFrame(BaseModel):
    ms: int = Field(strict=True, ge=0, le=2**53)
    hands: dict[HandSide, HandPoints]
    reset: list[HandSide] = Field(default_factory=list)


class RecordSampleRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=48)
    frames: list[list[list[float]]] = Field(..., min_length=4)
    num_slices: int = Field(default=1, ge=1, le=6)


class TrainRequest(BaseModel):
    epochs: int = Field(default=18, ge=4, le=100)
    use_shape_branch: bool | None = None
    include_idle_negatives: bool = False


class CreateCustomGestureRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=32)
    kind: str = Field(default="static", pattern="^(static|dynamic)$")
    threshold: float = Field(default=0.78, ge=0.55, le=0.96)
    enabled: bool = True
    mirror_hands: bool | None = None
    semantic_action: SemanticActionBinding | None = None
    pc_action: PcActionBinding | None = None


class UpdateCustomGestureRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=32)
    kind: str | None = Field(default=None, pattern="^(static|dynamic)$")
    threshold: float | None = Field(default=None, ge=0.55, le=0.96)
    enabled: bool | None = None
    mirror_hands: bool | None = None
    semantic_action: SemanticActionBinding | None = None
    pc_action: PcActionBinding | None = None
    clear_semantic_action: bool = False
    clear_pc_action: bool = False


class CustomSampleRequest(BaseModel):
    frames: list[list[list[float]]] = Field(..., min_length=4)
    num_slices: int = Field(default=1, ge=1, le=6)


class FinetuneCustomRequest(BaseModel):
    epochs: int = Field(default=16, ge=4, le=80)
    use_shape_branch: bool | None = None
    include_idle_negatives: bool = False


class RestoreCheckpointRequest(BaseModel):
    target: Literal["previous", "factory"] = "previous"


class TriggerActionRequest(BaseModel):
    action: str = Field(..., min_length=1, max_length=48)
    params: dict[str, Any] = Field(default_factory=dict)
    source_gesture: str = Field(default="api_trigger", max_length=64)


class LatencySampleRequest(BaseModel):
    stage: Literal["actuation", "event_to_key", "frame_to_key"] = "actuation"
    value_ms: LatencyMs | None = None
    samples: list[LatencyMs] | None = Field(default=None, min_length=1, max_length=240)


class ProfileActivateRequest(BaseModel):
    id: str = Field(..., min_length=1, max_length=32)


class ProfileContextRequest(BaseModel):
    process: str | None = Field(default=None, max_length=160)
    title: str | None = Field(default=None, max_length=240)
    auto: bool = True


class UploadCaseRequest(BaseModel):
    filename: str = Field(default="custom_case.html", max_length=128)
    html: str = Field(..., min_length=16)
    title: str | None = Field(default=None, max_length=64)
    emoji: str | None = Field(default=None, max_length=8)
    grade: str | None = Field(default=None, max_length=32)
    subject: str | None = Field(default=None, max_length=40)
    author: str | None = Field(default=None, max_length=32)
    summary: str | None = Field(default=None, max_length=240)
    engine: str | None = Field(default=None, max_length=24)
    tags: list[str] | str | None = None


class UpdateCaseRequest(BaseModel):
    html: str | None = Field(default=None, min_length=16)
    title: str | None = Field(default=None, max_length=64)
    emoji: str | None = Field(default=None, max_length=8)
    grade: str | None = Field(default=None, max_length=32)
    subject: str | None = Field(default=None, max_length=40)
    author: str | None = Field(default=None, max_length=32)
    summary: str | None = Field(default=None, max_length=240)
    engine: str | None = Field(default=None, max_length=24)
    tags: list[str] | str | None = None


class ImportCasesBundleRequest(BaseModel):
    zip_base64: str = Field(..., min_length=8)
