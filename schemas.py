from typing import List, Optional
from pydantic import BaseModel, Field, model_validator


class StructuredAddress(BaseModel):
    name: str = Field(..., description="Buyer or Consignee name")
    department: Optional[str] = Field(default="", description="Department or organization")
    address1: str = Field(default="")
    address2: Optional[str] = Field(default="")
    address3: Optional[str] = Field(default="")
    district: str = Field(..., description="District name")
    state: Optional[str] = Field(default="Tamil Nadu")
    pincode: str = Field(..., pattern=r"^\d{6}$", description="6-digit Indian pincode")


class LineItem(BaseModel):
    item_code: Optional[str] = ""
    description: str
    quantity: float = Field(..., ge=0)
    unit_price: float = Field(..., ge=0)
    line_total: float = Field(..., ge=0)


class ExtractedPO(BaseModel):
    po_number: str = Field(..., min_length=3)
    vendor_name: str = Field(..., min_length=2)
    tender_number: str = Field(..., description="e.g. 33857, 33868, 0038")
    tender_category: str = Field(..., description="WIRING, UPS, LAN, or IP CAMERA")
    buyer: StructuredAddress
    consignee: StructuredAddress
    items: List[LineItem] = Field(..., min_length=1)
    basic_price: float = Field(..., ge=0)
    gst: float = Field(..., ge=0)
    grand_total: float = Field(..., ge=0)
    confidence_score: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def verify_financial_math(self):
        if self.grand_total <= 0:
            raise ValueError("grand_total must be greater than 0.")
        if any(item.quantity <= 0 for item in self.items):
            raise ValueError("All line item quantities must be greater than 0.")

        # Allow ₹2 tolerance for rounding differences on Indian GST invoices
        expected_total = round(self.basic_price + self.gst, 2)
        if abs(expected_total - round(self.grand_total, 2)) > 2.0:
            raise ValueError(
                f"MathError: basic_price ({self.basic_price}) + gst ({self.gst}) = "
                f"{expected_total}, but grand_total is {self.grand_total}."
            )
        return self