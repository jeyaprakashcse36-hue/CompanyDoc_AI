
import json
from pathlib import Path

import fitz
from docx import Document


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

DOCUMENTS = [
    # FINANCE: 8 documents
    ("finance", "fin001", "Quarterly Revenue Report", "finance",
     ["Q3 revenue was $2.4 million.",
      "The enterprise software division contributed $1.5 million.",
      "The consulting division contributed $900,000."]),
    ("finance", "fin002", "Annual Department Budget", "internal",
     ["The annual operating budget is $5 million.",
      "Engineering receives $2 million.",
      "Human Resources receives $750,000."]),
    ("finance", "fin003", "Employee Salary Report", "finance",
     ["The fictional employee salary dataset is maintained by Finance.",
      "Salary changes require finance manager approval."]),
    ("finance", "fin004", "Expense Reimbursement Policy", "internal",
     ["Employees must submit expense claims within 30 days.",
      "Manager approval is required for expenses above $500."]),
    ("finance", "fin005", "Quarterly Profit Analysis", "finance",
     ["Q3 operating profit was $480,000.",
      "Operating expenses were $1.92 million."]),
    ("finance", "fin006", "Vendor Payment Schedule", "finance",
     ["Standard vendor payment terms are 30 days.",
      "Invoices above $25,000 require finance approval."]),
    ("finance", "fin007", "Financial Forecast", "executive",
     ["The projected annual revenue is $10 million.",
      "The expected annual growth rate is 12%."]),
    ("finance", "fin008", "Procurement Budget Controls", "internal",
     ["Department purchases require budget-owner approval.",
      "Purchase orders must be recorded before payment."]),

    # HR: 8 documents
    ("hr", "hr001", "Employee Leave Policy", "public",
     ["Employees receive 18 days of annual paid leave.",
      "Leave requests should be submitted through the HR portal."]),
    ("hr", "hr002", "Work From Home Policy", "public",
     ["Employees may work remotely up to two days per week.",
      "Remote work requires manager approval."]),
    ("hr", "hr003", "Employee Onboarding Guide", "public",
     ["New employees complete onboarding within five working days.",
      "IT provides laptop and account access."]),
    ("hr", "hr004", "Travel and Expense Policy", "internal",
     ["The daily meal reimbursement limit is $75.",
      "Hotel reimbursement is limited to $180 per night.",
      "Travel approval must be obtained before booking."]),
    ("hr", "hr005", "Attendance Policy", "internal",
     ["Employees must record attendance through the attendance portal.",
      "Employees should notify their manager about unplanned absence."]),
    ("hr", "hr006", "Performance Review Guidelines", "internal",
     ["Performance reviews occur twice per year.",
      "Managers document goals and feedback."]),
    ("hr", "hr007", "Employee Medical Benefits", "internal",
     ["Eligible employees receive company-sponsored medical coverage.",
      "Dependent coverage is subject to the benefits policy."]),
    ("hr", "hr008", "Executive Compensation Policy", "executive",
     ["Executive compensation is reviewed annually.",
      "Final compensation decisions require executive approval."]),

    # ENGINEERING: 8 documents
    ("engineering", "eng001", "API Development Standards", "public",
     ["All APIs must use versioned endpoints.",
      "Responses must follow the standard JSON schema."]),
    ("engineering", "eng002", "Deployment Guidelines", "internal",
     ["Production deployment requires an approved pull request.",
      "CI tests must pass before deployment."]),
    ("engineering", "eng003", "Database Backup Policy", "internal",
     ["Production databases are backed up every 24 hours.",
      "Backup restoration must be tested quarterly."]),
    ("engineering", "eng004", "Python Coding Standards", "public",
     ["Python code must follow PEP 8 conventions.",
      "Functions should have clear names and type hints."]),
    ("engineering", "eng005", "Incident Response Procedure", "internal",
     ["Critical incidents must be acknowledged within 15 minutes.",
      "The incident commander coordinates resolution."]),
    ("engineering", "eng006", "Cloud Infrastructure Architecture", "internal",
     ["Applications run in isolated environments.",
      "Production secrets must be stored outside source control."]),
    ("engineering", "eng007", "Security Architecture", "executive",
     ["Privileged access requires multi-factor authentication.",
      "Security exceptions require formal approval."]),
    ("engineering", "eng008", "Engineering Roadmap", "internal",
     ["The next release focuses on platform reliability.",
      "The engineering team targets 99.9% service availability."]),

    # LEGAL: 8 documents
    ("legal", "leg001", "Code of Business Conduct", "public",
     ["Employees must act honestly and professionally.",
      "Conflicts of interest must be disclosed."]),
    ("legal", "leg002", "Data Privacy Policy", "public",
     ["Personal data must be processed for legitimate purposes.",
      "Access to personal data must be limited."]),
    ("legal", "leg003", "Contract Approval Procedure", "internal",
     ["All contracts require legal review.",
      "Authorized signatories must approve final agreements."]),
    ("legal", "leg004", "Vendor Confidentiality Agreement", "internal",
     ["Confidential vendor information must not be disclosed.",
      "Contractors must comply with confidentiality obligations."]),
    ("legal", "leg005", "Intellectual Property Policy", "internal",
     ["Company-developed software belongs to the company.",
      "Third-party licenses must be reviewed before use."]),
    ("legal", "leg006", "Litigation Risk Assessment", "executive",
     ["Legal leadership reviews material litigation risks.",
      "Sensitive case assessments are restricted to authorized executives."]),
    ("legal", "leg007", "Executive Partnership Agreement", "executive",
     ["Strategic partnership terms require executive approval.",
      "Commercial terms remain confidential."]),
    ("legal", "leg008", "Regulatory Compliance Framework", "internal",
     ["Compliance obligations are reviewed annually.",
      "Material compliance violations must be escalated to Legal."]),
]


def create_markdown(path, title, sentences):
    content = f"# {title}\n\n"
    content += "## Overview\n\n"
    content += sentences[0] + "\n\n"

    content += "## Policy Details\n\n"
    for sentence in sentences[1:]:
        content += f"- {sentence}\n"

    path.write_text(content, encoding="utf-8")


def create_docx(path, title, sentences):
    doc = Document()
    doc.add_heading(title, level=1)
    doc.add_heading("Overview", level=2)
    doc.add_paragraph(sentences[0])

    doc.add_heading("Policy Details", level=2)

    for sentence in sentences[1:]:
        doc.add_paragraph(sentence, style="List Bullet")

    # Include a real table to support table-aware ingestion.
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"

    table.rows[0].cells[0].text = "Attribute"
    table.rows[0].cells[1].text = "Value"

    for index, sentence in enumerate(sentences, start=1):
        cells = table.add_row().cells
        cells[0].text = f"Rule {index}"
        cells[1].text = sentence

    doc.save(path)


def create_pdf(path, title, sentences):
    pdf = fitz.open()
    page = pdf.new_page()

    content = title + "\n\nOverview\n\n"
    content += sentences[0] + "\n\nPolicy Details\n\n"

    for sentence in sentences[1:]:
        content += "- " + sentence + "\n"

    page.insert_textbox(
        fitz.Rect(50, 50, 550, 750),
        content,
        fontsize=11
    )

    pdf.save(path)
    pdf.close()


def main():
    manifest = []
    formats = ["md", "docx", "pdf", "md",
               "docx", "pdf", "md", "pdf"]

    for department, doc_id, title, access, sentences in DOCUMENTS:

        index = len(manifest)
        file_type = formats[index % len(formats)]

        folder = DATA_DIR / department
        folder.mkdir(parents=True, exist_ok=True)

        file_path = folder / f"{doc_id}.{file_type}"

        if file_type == "md":
            create_markdown(file_path, title, sentences)

        elif file_type == "docx":
            create_docx(file_path, title, sentences)

        elif file_type == "pdf":
            create_pdf(file_path, title, sentences)

        role_mapping = {
            "public": ["intern", "employee",
                       "finance_manager", "executive"],
            "internal": ["employee",
                         "finance_manager", "executive"],
            "finance": ["finance_manager", "executive"],
            "executive": ["executive"]
        }

        manifest.append({
            "doc_id": doc_id,
            "title": title,
            "department": department,
            "file_type": file_type,
            "access_level": access,
            "allowed_roles": role_mapping[access],
            "source_path": str(file_path.relative_to(BASE_DIR))
        })

        print(f"Created: {file_path}")

    manifest_path = DATA_DIR / "manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8"
    )

    print("\nDataset generation completed.")
    print(f"Total documents: {len(manifest)}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
