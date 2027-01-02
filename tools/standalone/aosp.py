"""Gitiles archive validation and extraction for Android platform sources."""
import hashlib, json, os, tarfile
from pathlib import Path

def content_digest(path):
    # Gitiles regenerates tar timestamps for each request. Pin the ordered
    # entries and their extracted data, independent of tar and gzip metadata.
    result=hashlib.sha256()
    with tarfile.open(path,'r|gz') as archive:
        for item in archive:
            if not (item.isfile() or item.isdir() or item.issym()):
                raise ValueError('Unexpected AOSP archive member: '+item.name)
            header=[item.name,item.type.decode('ascii'),item.mode,item.linkname,item.size]
            result.update(json.dumps(header,separators=(',',':')).encode()+b'\n')
            if item.isfile():
                with archive.extractfile(item) as data:
                    result.update(hashlib.file_digest(data,'sha256').digest())
    return result.hexdigest()

def unpack(path,dest,root):
    dest.mkdir(parents=True,exist_ok=True)
    with tarfile.open(path) as archive:
        for item in archive:
            target=dest/item.name
            if not target.resolve().is_relative_to(root):raise ValueError(item.name)
            # AOSP headers may point to a different exported subtree.
            if item.issym():
                if Path(item.linkname).is_absolute() or not (target.parent/item.linkname).resolve().is_relative_to(root):
                    raise ValueError(item.name)
                target.parent.mkdir(exist_ok=True,parents=True)
                if target.is_symlink() and os.readlink(target)==item.linkname:continue
                target.symlink_to(item.linkname)
            else:archive.extract(item,dest,filter='data')

