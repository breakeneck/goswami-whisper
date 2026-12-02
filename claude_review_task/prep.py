import sys,subprocess
def q(sql):
    return subprocess.run(['docker','exec','-i','goswami-db','psql','-U','postgres','-d','goswami','-A','-t','-q','-c',sql],capture_output=True,text=True).stdout
for i in sys.argv[1:]:
    ai=q(f"select text_ai from media where id={i}").rstrip('\n'); wh=q(f"select transcribe_txt from media where id={i}")
    open(f'work/{i}.ai.txt','w').write(ai); open(f'work/{i}.wh.txt','w').write(wh)
    chunks=[];cur=''
    for p in ai.split('\n'):
        if cur and len(cur)+len(p)>6000: chunks.append(cur);cur=p
        else: cur=(cur+'\n'+p) if cur else p
    if cur: chunks.append(cur)
    for n,c in enumerate(chunks): open(f'work/{i}.c{n}.txt','w').write(c)
    print(i,len(ai),len(wh),len(chunks))
