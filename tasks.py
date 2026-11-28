import os
from celery import Celery
from dotenv import load_dotenv

from database import SessionLocal, POTracking, EmailTracking
from extractor import extract_with_auto_heal
from notifier import send_batch_summary_email  # <-- NEW

load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
celery_app = Celery("po_tasks", broker=REDIS_URL, backend=REDIS_URL)


@celery_app.task(bind=True, max_retries=2, default_retry_delay=5)
def process_po_task(self, po_id: int):
    db = SessionLocal()
    try:
        po = db.query(POTracking).filter_by(id=po_id).first()
        if not po:
            return {"error": f"PO ID {po_id} not found"}

        result = extract_with_auto_heal(po.file_path)
        email_rec = db.query(EmailTracking).filter_by(email_id=po.email_id).first()

        if result["status"] == "SUCCESS":
            data = result["data"]
            # Check if this PO number was already processed in a different PDF
            existing_po = (
                db.query(POTracking)
                .filter(POTracking.po_number == data["po_number"], POTracking.id != po.id)
                .first()
            )
            if existing_po:
                po.status = "DUPLICATE"
                po.error_reason = f"Already Processed (PO {data['po_number']})"
                if email_rec:
                    dups = list(email_rec.duplicate_pos or [])
                    dups.append(data["po_number"])
                    email_rec.duplicate_pos = dups
                    email_rec.failed_count += 1
            else:
                po.po_number = data["po_number"]
                po.tender_category = data["tender_category"]
                po.tender_number = data["tender_number"]
                po.buyer_json = data["buyer"]
                po.consignee_json = data["consignee"]
                po.items_json = data["items"]
                po.basic_price = data["basic_price"]
                po.gst = data["gst"]
                po.grand_total = data["grand_total"]
                po.confidence_score = data["confidence_score"]
                po.status = "SUCCESS"
                po.error_reason = None
                if email_rec:
                    email_rec.completed_count += 1
        else:
            po.status = "NEEDS_REVIEW"
            po.error_reason = result["error"]
            if email_rec:
                email_rec.failed_count += 1

        if email_rec and (email_rec.completed_count + email_rec.failed_count >= email_rec.total_pos):
            email_rec.status = "COMPLETED"

        db.commit()

        # <-- NEW: Send Mailpit HTML summary once the batch completes
        if email_rec and email_rec.status == "COMPLETED":
            batch_pos = db.query(POTracking).filter_by(email_id=email_rec.email_id).all()
            send_batch_summary_email(email_rec, batch_pos)

        return {"po_id": po_id, "status": po.status, "tier": result["tier"]}

    except Exception as exc:
        db.rollback()
        raise self.retry(exc=exc)
    finally:
        db.close()