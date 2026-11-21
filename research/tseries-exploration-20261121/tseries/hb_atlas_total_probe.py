"""Acquire one solvent-containing ATLAS archive through MiniTopol."""
import argparse
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from minitopol.atlas import AtlasClient

from .data import registry
from .hb_single_structure import ROOT


class RangedArchive:
    """Adapt a large archive to MiniTopol's streaming opener interface."""
    chunk_size=32*1024**2
    workers=2

    def __init__(self,request,timeout):
        self.request=request
        self.timeout=timeout
        _,self.total,self.modified=self.fetch(0,0)
        self.headers={"Content-Length":str(self.total)}
        self.position=0
        self.next_offset=0
        self.pending={}
        self.current=b""
        self.executor=ThreadPoolExecutor(self.workers)
        for _ in range(self.workers):
            self.schedule()

    def fetch(self,start,end):
        length=end-start+1
        command=["curl.exe","--silent","--show-error","--location","--max-time",str(self.timeout),
                 "--range",f"{start}-{end}","--max-filesize",str(length),"--output","-",
                 "--write-out","\n%{response_code}\n%header{content-range}\n%header{last-modified}",
                 self.request.full_url]
        for attempt in range(3):
            try:
                result=subprocess.run(command,capture_output=True,timeout=self.timeout+5,
                                      creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                if result.returncode:
                    raise OSError(result.stderr.decode(errors="replace").strip())
                metadata=result.stdout[length:].decode("ascii").split("\n",3)
                if len(metadata)!=4 or metadata[1]!="206":
                    raise ValueError(f"Unexpected ATLAS response for bytes {start}-{end}")
                match=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",metadata[2])
                if not match or tuple(map(int,match.groups()[:2]))!=(start,end):
                    raise ValueError(f"ATLAS response does not match bytes {start}-{end}")
                return result.stdout[:length],int(match.group(3)),metadata[3]
            except (OSError,subprocess.TimeoutExpired):
                if attempt==2:
                    raise
                time.sleep(2**attempt)

    def schedule(self):
        start=self.next_offset
        if start>=self.total:
            return
        end=min(start+self.chunk_size,self.total)-1
        self.pending[start]=self.executor.submit(self.fetch,start,end)
        self.next_offset=end+1

    def read(self,size):
        if self.position==self.total:
            return b""
        offset=self.position%self.chunk_size
        if not offset:
            self.current,total,modified=self.pending.pop(self.position).result()
            if total!=self.total or modified!=self.modified:
                raise ValueError("The ATLAS archive changed during download")
            self.schedule()
            if self.position%(4*self.chunk_size)==0:
                print(f"ATLAS transfer {self.position}/{self.total} bytes",flush=True)
        part=self.current[offset:offset+size]
        self.position+=len(part)
        return part

    def __enter__(self):
        return self

    def __exit__(self,exc_type,exc,tb):
        self.executor.shutdown(wait=True,cancel_futures=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("protein")
    args=parser.parse_args()
    reg=registry(ROOT,args.protein)
    result=AtlasClient(timeout=60,opener=RangedArchive).download(reg.workspace,args.protein,"total")
    print(result,flush=True)


if __name__=="__main__":
    main()
