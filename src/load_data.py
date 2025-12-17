import pandas as pd

def load_jobs():
    df = pd.read_csv("job_title_des.csv")
    df.columns = [c.lower() for c in df.columns]
    
    title_col = [c for c in df.columns if "title" in c][0]
    desc_col = [c for c in df.columns if "description" in c][0]
    
    # Create unique assessment IDs
    df["assessment_id"] = "SHL-" + (df.index + 1).astype(str).str.zfill(3)
    df["assessment_name"] = df[title_col] + " Assessment"
    
    # Enhanced document with structured info
    df["document"] = (
        "ASSESSMENT ID: " + df["assessment_id"] + "\n" +
        "ROLE: " + df[title_col] + "\n" +
        "DESCRIPTION: " + df[desc_col] + "\n" +
        "ASSESSMENT URL: https://assessments.shl.com/take/" + df["assessment_id"]
    )
    
    # Store metadata for later use
    df["metadata"] = df.apply(lambda row: {
        "assessment_id": row["assessment_id"],
        "role": row[title_col],
        "description": row[desc_col],
        "url": f"https://assessments.shl.com/take/{row['assessment_id']}"
    }, axis=1)
    
    return df[["assessment_id", "assessment_name", "document", "metadata"]]