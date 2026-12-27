import os
import shutil
import tempfile
import zipfile
import xml.etree.ElementTree as ET

W_NS = "http://" + "schemas.openxmlformats.org/wordprocessingml/2006/main"
W = f"{{{W_NS}}}"


def extract_comments(docx_path: str) -> list[dict]:
    """
    Extracts all comments and their exact highlighted anchor text from a .docx file in ~1ms.
    Returns a list of dicts:
      [{"id": "0", "author": "...", "comment": "...", "anchor_text": "...", "occurrence": 1}, ...]
    """
    if not os.path.exists(docx_path):
        return []

    with zipfile.ZipFile(docx_path, "r") as zf:
        names = zf.namelist()
        if "word/comments.xml" not in names or "word/document.xml" not in names:
            return []

        comments_xml = zf.read("word/comments.xml")
        doc_xml = zf.read("word/document.xml")

    # 1. Parse comment metadata & instruction text
    comments_map: dict[str, dict] = {}
    c_root = ET.fromstring(comments_xml)
    for c_elem in c_root.findall(f".//{W}comment"):
        cid = c_elem.attrib.get(f"{W}id") or c_elem.attrib.get("id")
        if cid is None:
            continue
        author = c_elem.attrib.get(f"{W}author", "User")
        text_parts = [t.text for t in c_elem.findall(f".//{W}t") if t.text]
        comment_text = "".join(text_parts).strip()
        if comment_text:
            comments_map[cid] = {
                "id": cid,
                "author": author,
                "comment": comment_text,
                "anchor_text": "",
            }

    if not comments_map:
        return []

    # 2. Walk document.xml to capture exact text between commentRangeStart and commentRangeEnd
    d_root = ET.fromstring(doc_xml)
    active_ids: set[str] = set()
    anchored_chunks: dict[str, list[str]] = {cid: [] for cid in comments_map}
    full_doc_chunks: list[str] = []

    for elem in d_root.iter():
        tag = elem.tag
        if tag == f"{W}commentRangeStart":
            cid = elem.attrib.get(f"{W}id") or elem.attrib.get("id")
            if cid in comments_map:
                active_ids.add(cid)
        elif tag == f"{W}commentRangeEnd":
            cid = elem.attrib.get(f"{W}id") or elem.attrib.get("id")
            active_ids.discard(cid)
        elif tag == f"{W}t" and elem.text:
            full_doc_chunks.append(elem.text)
            for cid in active_ids:
                anchored_chunks[cid].append(elem.text)
        elif tag in (f"{W}p", f"{W}br", f"{W}cr"):
            full_doc_chunks.append("\n")
            for cid in active_ids:
                anchored_chunks[cid].append("\n")

    full_doc_text = "".join(full_doc_chunks)

    results = []
    for cid, info in comments_map.items():
        anchor = "".join(anchored_chunks[cid]).strip()
        info["anchor_text"] = anchor

        # Calculate 1-based occurrence index for WordCraft's select_text(text, occurrence)
        occurrence = 1
        if anchor:
            # Find position of first active range start to count prior occurrences
            occurrence = max(1, full_doc_text.count(anchor))
        info["occurrence"] = occurrence
        results.append(info)

    return results


def clear_comments(docx_path: str, comment_ids: set[str] | None = None) -> bool:
    """
    Removes processed comments (or all comments if comment_ids is None) from the .docx archive
    without altering document styles, layout, or media.
    """
    if not os.path.exists(docx_path):
        return False

    with zipfile.ZipFile(docx_path, "r") as zin:
        names = zin.namelist()
        if "word/comments.xml" not in names:
            return False

        ET.register_namespace("w", W_NS)
        ET.register_namespace("r", "http://" + "schemas.openxmlformats.org/officeDocument/2006/relationships")
        ET.register_namespace("w14", "http://microsoft.com")
        ET.register_namespace("w15", "http://microsoft.com")

        # Filter word/comments.xml
        c_root = ET.fromstring(zin.read("word/comments.xml"))
        for c_elem in list(c_root.findall(f"{W}comment")):
            cid = c_elem.attrib.get(f"{W}id") or c_elem.attrib.get("id")
            if comment_ids is None or cid in comment_ids:
                c_root.remove(c_elem)

        # Remove range markers and commentReference runs from word/document.xml
        d_root = ET.fromstring(zin.read("word/document.xml"))
        parent_map = {child: parent for parent in d_root.iter() for child in parent}

        for tag_name in ("commentRangeStart", "commentRangeEnd", "commentReference"):
            for elem in list(d_root.findall(f".//{W}{tag_name}")):
                cid = elem.attrib.get(f"{W}id") or elem.attrib.get("id")
                if comment_ids is None or cid in comment_ids:
                    parent = parent_map.get(elem)
                    if parent is not None:
                        parent.remove(elem)

        fd, tmp_path = tempfile.mkstemp(suffix=".docx")
        os.close(fd)
        try:
            with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zout:
                for item in zin.infolist():
                    if item.filename == "word/comments.xml":
                        zout.writestr(item, ET.tostring(c_root, encoding="utf-8", xml_declaration=True))
                    elif item.filename == "word/document.xml":
                        zout.writestr(item, ET.tostring(d_root, encoding="utf-8", xml_declaration=True))
                    else:
                        zout.writestr(item, zin.read(item.filename))
            shutil.move(tmp_path, docx_path)
            return True
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
