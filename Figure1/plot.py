"""Export the editable slide to PDF with LibreOffice, preserving the paper PDF."""

from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def export():
    src = HERE / (HERE.name.lower() + ".pptx")
    out = HERE / "reproduced"
    out.mkdir(exist_ok=True)
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if not office:
        mac = Path("/Applications/LibreOffice.app/Contents/MacOS/soffice")
        if not mac.exists():
            raise SystemExit("Install LibreOffice or export the PPTX to PDF in PowerPoint.")
        office = str(mac)
    with tempfile.TemporaryDirectory() as tmp:
        profile = (Path(tmp) / "profile").as_uri()
        subprocess.run(
            [
                office,
                f"-env:UserInstallation={profile}",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                tmp,
                str(src),
            ],
            check=True,
        )
        pdf = Path(tmp) / src.with_suffix(".pdf").name
        if not pdf.is_file():
            raise RuntimeError(f"Could not convert {src.name}")
        shutil.copyfile(pdf, out / pdf.name)
        print(out / pdf.name)


if __name__ == "__main__":
    export()
