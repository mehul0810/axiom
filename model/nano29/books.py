"""Import only editorial XHTML paragraphs, never scripts, covers, notes or quoted verse."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree as xml
from zipfile import ZipFile

from model.nano.data import BASE
from model.nano11.sources import digest

HERE = Path(__file__).parent
PIN = HERE/"sources.json"
RUN = BASE/"experiment29"
STORE = RUN/"books"
# English originals, all first published before 1910. Split by author.
TITLES = (
    "jane-austen_pride-and-prejudice","charles-dickens_great-expectations",
    "mary-shelley_frankenstein","charlotte-bronte_jane-eyre",
    "louisa-may-alcott_little-women","george-eliot_silas-marner",
    "elizabeth-gaskell_north-and-south","wilkie-collins_the-moonstone",
    "anthony-trollope_the-warden","anne-bronte_agnes-grey",
    "charles-darwin_the-voyage-of-the-beagle","henry-david-thoreau_walden",
    "benjamin-franklin_the-autobiography-of-benjamin-franklin",
    "robert-louis-stevenson_treasure-island","george-macdonald_the-princess-and-the-goblin",
    "arthur-conan-doyle_the-adventures-of-sherlock-holmes",
    "l-m-montgomery_anne-of-green-gables","jerome-k-jerome_three-men-in-a-boat",
    "oscar-wilde_the-picture-of-dorian-gray")
DEV = {"anne-bronte_agnes-grey","jerome-k-jerome_three-men-in-a-boat"}
TEST = {"george-eliot_silas-marner","robert-louis-stevenson_treasure-island"}


def get(url):
    return subprocess.run(["curl","--proto","=https","--proto-redir","=https","-fsSL","--max-time","75",
                           "--max-filesize","41943040","--retry","2",url],check=True,stdout=subprocess.PIPE).stdout


def extract(data):
    with ZipFile(io.BytesIO(data)) as z:
        members = {m.filename.split("/",1)[-1]:m for m in z.infolist()
                   if m.filename.endswith((".xhtml","content.opf"))}
        if sum(m.file_size for m in members.values())>30_000_000:
            raise ValueError("Unexpected archive size")
        metadata = z.read(members["src/epub/content.opf"]).decode()
        if "CC0 1.0" not in metadata or "United States public domain" not in metadata:
            raise ValueError("Missing rights declaration")
        records = []
        for member,file in sorted(members.items()):
            if not re.fullmatch(r"src/epub/text/[^/]+\.xhtml",member):
                continue
            body = z.read(file)
            if b"<!" in body.replace(b"<!--",b""):
                raise ValueError("Unexpected XML markup")
            root = xml.fromstring(body)
            content = root.find("{*}body")
            if content is None or "bodymatter" not in content.get("{http://www.idpf.org/2007/ops}type",""):
                continue
            for section in content.iter():
                if section.tag.split("}")[-1] not in ("section","article"):
                    continue
                for paragraph in section.findall("{*}p"):
                    if any(el.tag.split("}")[-1] not in ("p","i","em","b","strong","span","abbr","q")
                           for el in paragraph.iter()):
                        continue
                    text = "".join(paragraph.itertext()).replace("\u2060","").replace("\u00ad","")
                    records.append(" ".join(text.split()))
        return records


def fetch(title,pinned=None):
    if title not in TITLES:
        raise ValueError("Unknown edition")
    repo = "standardebooks/"+title
    rev = pinned["revision"] if pinned else json.loads(get("https://api.github.com/repos/"+repo+"/commits/HEAD"))["sha"]
    if not re.fullmatch("[0-9a-f]{40}",rev):
        raise ValueError("Invalid revision")
    rows = extract(get("https://codeload.github.com/"+repo+"/zip/"+rev))
    if not rows:
        raise ValueError("No eligible chapter text")
    data = ("\n".join(rows)+"\n").encode()
    record = dict(revision=rev,paragraphs=len(rows),sha256=hashlib.sha256(data).hexdigest())
    if pinned is not None and record!=pinned:
        raise ValueError("Source mismatch")
    path = STORE/(title+".txt")
    if not path.exists():
        with path.open("xb") as out:
            out.write(data)
    if digest(path)!=record["sha256"]:
        raise ValueError("Different cached edition")
    return record


def load(title):
    record = json.loads(PIN.read_text())[title]
    path = STORE/(title+".txt")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=record["sha256"]:
        raise ValueError("Changed source material")
    return data.decode("utf8").splitlines()


def main():
    STORE.mkdir(mode=0o700,exist_ok=True,parents=True)
    with ThreadPoolExecutor(3) as workers:
        for title,r in workers.map(recover,json.loads(PIN.read_text()).items()):
            print(title,r["paragraphs"])


def recover(item):
    name,record = item
    return name,fetch(name,record)


if __name__=="__main__":
    main()
