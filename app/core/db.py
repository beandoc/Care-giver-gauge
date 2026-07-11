import os
import uuid
import datetime
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from app.core.models import (
    Base,
    Domain,
    Item,
    ItemTranslation,
    CalibrationVersion,
    ItemParameter,
    CatConfigVersion,
    DomainWeightsVersion,
    EngineVersion,
    AppUser
)
from app.core.clinical.engine import get_calibrated_parameters, ENGINE_VERSION, WEIGHTS_VERSION, CALIBRATION_VERSION

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///cgg.db")

# Create engine and session maker
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db_connection():
    """Fallback database connection helper for older direct queries."""
    import sqlite3
    conn = sqlite3.connect("cgg.db")
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes tables and seeds default psychometric calibration configurations."""
    Base.metadata.create_all(bind=engine)
    
    db = SessionLocal()
    try:
        # 1. Seed Engine Version
        engine_ver = db.get(EngineVersion, ENGINE_VERSION)
        if not engine_ver:
            engine_ver = EngineVersion(
                id=ENGINE_VERSION,
                semver=ENGINE_VERSION,
                notes="Initial release of local FastAPI IRT PCM adaptive and CTT parser engine."
            )
            db.add(engine_ver)

        # 2. Seed Default App User (Dr. Joshi)
        default_user_id = uuid.UUID("11111111-1111-1111-1111-111111111111")
        user = db.get(AppUser, default_user_id)
        if not user:
            user = AppUser(
                id=default_user_id,
                name="Dr. Joshi (OPD Pune)",
                role="clinician"
            )
            db.add(user)

        # 3. Seed Weights Configuration
        default_weights_id = uuid.UUID("22222222-2222-2222-2222-222222222222")
        weights_ver = db.get(DomainWeightsVersion, default_weights_id)
        if not weights_ver:
            weights_ver = DomainWeightsVersion(
                id=default_weights_id,
                label=WEIGHTS_VERSION,
                weights={
                    "physical": 0.20,
                    "medical": 0.20,
                    "cognitive_behavioral": 0.20,
                    "safety": 0.20,
                    "psychosocial": 0.10,
                    "resource": 0.10
                },
                rationale="Expert consensus weights mapping generic elder caregiving constraints.",
                derivation="expert"
            )
            db.add(weights_ver)

        # 4. Seed Calibration Version
        default_cal_id = uuid.UUID("33333333-3333-3333-3333-333333333333")
        cal_ver = db.get(CalibrationVersion, default_cal_id)
        if not cal_ver:
            cal_ver = CalibrationVersion(
                id=default_cal_id,
                label=f"Pune Calibration Baseline v{CALIBRATION_VERSION}",
                model="PCM",
                fitted_on=datetime.date(2026, 7, 10),
                sample_n=320,
                notes="Standard polytomous Partial Credit Model (PCM) baseline."
            )
            db.add(cal_ver)

        # 5. Seed CAT Config Version
        default_cat_config_id = uuid.UUID("44444444-4444-4444-4444-444444444444")
        cat_config = db.get(CatConfigVersion, default_cat_config_id)
        if not cat_config:
            cat_config = CatConfigVersion(
                id=default_cat_config_id,
                label="MFI 3-8 CAT Config",
                selection_method="MFI",
                estimation="EAP",
                se_target={"medical": 0.32, "safety": 0.32, "default": 0.45},
                min_items_per_side=3,
                max_items_per_side=8
            )
            db.add(cat_config)

        # 6. Seed Domains & Items from geriatric_v1.json
        params_data = get_calibrated_parameters("v1")
        
        # Ensure all domains exist
        domain_codes = ["physical", "medical", "cognitive_behavioral", "safety", "psychosocial", "resource"]
        domain_names = {
            "physical": "Physical & ADLs",
            "medical": "Medical Tasks",
            "safety": "Safety & Supervision",
            "cognitive_behavioral": "Cognitive & Behavioral Mood",
            "psychosocial": "Psychosocial Impact",
            "resource": "Community & Resource Support"
        }
        for code in domain_codes:
            dom = db.get(Domain, code)
            if not dom:
                dom = Domain(
                    code=code,
                    name=domain_names[code],
                    is_two_dimensional=(code == "psychosocial")
                )
                db.add(dom)
        
        db.commit()

        # Seed items
        for dom_code, dom_meta in params_data.get("domains", {}).items():
            items_dict = dom_meta.get("items", {})
            for item_key, item_val in items_dict.items():
                item_uuid = uuid.uuid5(uuid.NAMESPACE_DNS, item_key)
                
                # Check if item exists
                existing_item = db.get(Item, item_uuid)
                if not existing_item:
                    # Create Item
                    new_item = Item(
                        id=item_uuid,
                        domain_code=dom_code,
                        side=item_val["side"],
                        task_rung=item_val.get("task_rung", 1),
                        is_anchor=item_val.get("is_anchor", False),
                        is_performance_based=item_val.get("is_performance_based", False),
                        n_categories=len(item_val["thresholds"]) + 1,
                        active=True
                    )
                    db.add(new_item)

                    # Create Item Translation (stub English stem)
                    translation = ItemTranslation(
                        id=uuid.uuid4(),
                        item_id=item_uuid,
                        language="en",
                        stem=f"Check-in item for {item_key.replace('_', ' ')}",
                        category_labels=["Independent", "Mild Support", "Substantial Support", "Dependent"]
                    )
                    db.add(translation)

                    # Create Item Parameter
                    param = ItemParameter(
                        id=uuid.uuid4(),
                        item_id=item_uuid,
                        calibration_version_id=default_cal_id,
                        thresholds=item_val["thresholds"],
                        discrimination=1.0,
                        infit=1.0,
                        outfit=1.0
                    )
                    db.add(param)
                    
        db.commit()

        # Seed caregiver educational lessons
        from app.core.models import EducationalResource
        
        resources_list = [
            {
                "id": uuid.UUID("a1111111-1111-1111-1111-111111111111"),
                "domain_code": "physical",
                "title": "Safe Transfers from Bed to Wheelchair",
                "description": "Learn proper body mechanics to avoid caregiver back injury while transferring patients.",
                "language": "en",
                "content_markdown": "Keep your back straight, bend your knees, and pivot using your legs instead of twisting your waist.",
                "difficulty_rung": 2,
                "media_url": "https://caregiver-guide.org/transfers.mp4"
            },
            {
                "id": uuid.UUID("b1111111-1111-1111-1111-111111111111"),
                "domain_code": "medical",
                "title": "Safe Feeding with Ryle's Tube",
                "description": "Step-by-step instructions for preparing feeds and flushing tubes safely to avoid aspiration.",
                "language": "en",
                "content_markdown": "Always elevate the patient's head to 45 degrees, check gastric residual volume, and flush with 30ml water after every feed.",
                "difficulty_rung": 3,
                "media_url": "https://caregiver-guide.org/rylestube.mp4"
            },
            {
                "id": uuid.UUID("c1111111-1111-1111-1111-111111111111"),
                "domain_code": "safety",
                "title": "Home Oxygen Cylinder Safety Tiers",
                "description": "Essential hazard checks for mechanical ventilators and backup cylinders at home.",
                "language": "en",
                "content_markdown": "Ensure backup batteries are charged, check oxygen flow meters, keep cylinders 10 feet away from open flames/kitchen, and have backup contacts ready.",
                "difficulty_rung": 4,
                "media_url": "https://caregiver-guide.org/oxygensafety.mp4"
            }
        ]

        for res in resources_list:
            existing_res = db.get(EducationalResource, res["id"])
            if not existing_res:
                new_res = EducationalResource(**res)
                db.add(new_res)
                
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"Error seeding database: {e}")

    finally:
        db.close()
