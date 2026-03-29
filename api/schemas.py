from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field


class ClientFeatures(BaseModel):
    NAME_CONTRACT_TYPE: Literal["Cash loans", "Revolving loans"]
    CODE_GENDER: Literal["M", "F", "XNA"] | None = None
    FLAG_OWN_CAR: Literal["Y", "N"] | None = None
    FLAG_OWN_REALTY: Literal["Y", "N"] | None = None

    CNT_CHILDREN: int | None = Field(default=None, ge=0)

    AMT_INCOME_TOTAL: float = Field(..., gt=0)
    AMT_CREDIT: float = Field(..., gt=0)
    AMT_ANNUITY: float | None = Field(default=None, gt=0)
    AMT_GOODS_PRICE: float | None = Field(default=None, gt=0)

    NAME_TYPE_SUITE: str | None = None
    NAME_INCOME_TYPE: str | None = None
    NAME_EDUCATION_TYPE: str | None = None
    NAME_FAMILY_STATUS: str | None = None
    NAME_HOUSING_TYPE: str | None = None

    REGION_POPULATION_RELATIVE: float | None = None

    DAYS_BIRTH: int
    DAYS_EMPLOYED: int | None = None
    DAYS_REGISTRATION: float | None = None
    DAYS_ID_PUBLISH: int | None = None

    OWN_CAR_AGE: float | None = Field(default=None, ge=0)

    FLAG_MOBIL: int | None = Field(default=None, ge=0, le=1)
    FLAG_EMP_PHONE: int | None = Field(default=None, ge=0, le=1)
    FLAG_WORK_PHONE: int | None = Field(default=None, ge=0, le=1)
    FLAG_CONT_MOBILE: int | None = Field(default=None, ge=0, le=1)
    FLAG_PHONE: int | None = Field(default=None, ge=0, le=1)
    FLAG_EMAIL: int | None = Field(default=None, ge=0, le=1)

    OCCUPATION_TYPE: str | None = None
    CNT_FAM_MEMBERS: float | None = Field(default=None, ge=1)

    REGION_RATING_CLIENT: int | None = None
    REGION_RATING_CLIENT_W_CITY: int | None = None

    WEEKDAY_APPR_PROCESS_START: str | None = None
    HOUR_APPR_PROCESS_START: int | None = Field(default=None, ge=0, le=23)

    REG_REGION_NOT_LIVE_REGION: int | None = Field(default=None, ge=0, le=1)
    REG_REGION_NOT_WORK_REGION: int | None = Field(default=None, ge=0, le=1)
    LIVE_REGION_NOT_WORK_REGION: int | None = Field(default=None, ge=0, le=1)
    REG_CITY_NOT_LIVE_CITY: int | None = Field(default=None, ge=0, le=1)
    REG_CITY_NOT_WORK_CITY: int | None = Field(default=None, ge=0, le=1)
    LIVE_CITY_NOT_WORK_CITY: int | None = Field(default=None, ge=0, le=1)

    ORGANIZATION_TYPE: str | None = None

    EXT_SOURCE_1: float | None = None
    EXT_SOURCE_2: float | None = None
    EXT_SOURCE_3: float | None = None

    OBS_30_CNT_SOCIAL_CIRCLE: float | None = Field(default=None, ge=0)
    DEF_30_CNT_SOCIAL_CIRCLE: float | None = Field(default=None, ge=0)
    OBS_60_CNT_SOCIAL_CIRCLE: float | None = Field(default=None, ge=0)
    DEF_60_CNT_SOCIAL_CIRCLE: float | None = Field(default=None, ge=0)

    DAYS_LAST_PHONE_CHANGE: float | None = None

    AMT_REQ_CREDIT_BUREAU_HOUR: float | None = Field(default=None, ge=0)
    AMT_REQ_CREDIT_BUREAU_DAY: float | None = Field(default=None, ge=0)
    AMT_REQ_CREDIT_BUREAU_WEEK: float | None = Field(default=None, ge=0)
    AMT_REQ_CREDIT_BUREAU_MON: float | None = Field(default=None, ge=0)
    AMT_REQ_CREDIT_BUREAU_QRT: float | None = Field(default=None, ge=0)
    AMT_REQ_CREDIT_BUREAU_YEAR: float | None = Field(default=None, ge=0)

    model_config = {
        "extra": "ignore"
    }


class PredictionResponse(BaseModel):
    score: float = Field(..., ge=0, le=1)
    missing_fields: list[str]
    missing_fields_count: int = Field(..., ge=0)
    input_completeness: float = Field(..., ge=0, le=1)


class BatchPredictionRequest(BaseModel):
    items: List[ClientFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPredictionItem(BaseModel):
    index: int
    score: float = Field(..., ge=0, le=1)
    missing_fields: list[str]
    missing_fields_count: int = Field(..., ge=0)
    input_completeness: float = Field(..., ge=0, le=1)


class BatchPredictionResponse(BaseModel):
    predictions: List[BatchPredictionItem]