import sys,glob,json,subprocess
i=sys.argv[1]
N=len(glob.glob(f'work/{i}.c[0-9]*.txt'))
import os
miss=[k for k in range(N) if not os.path.exists(f'work/{i}.seen{k}')]
if miss:
    sys.exit(f'ВІДМОВА: шматки {miss} не переглянуто через show.py; прочитай їх і повтори apply.py')
out='\n'.join(open(f'work/{i}.o{k}.txt').read() for k in range(N))
open(f'work/{i}.claude.txt','w').write(out)
log=[x for k in range(N) for x in json.load(open(f'work/{i}.log{k}.json'))]
json.dump(log,open(f'changes/{i}.json','w'),ensure_ascii=False,indent=1)
assert '$CLAUDE$' not in out
open(f'work/load_{i}.sql','w').write(f"UPDATE media SET text_claude = $CLAUDE${out}$CLAUDE$ WHERE id = {i};\n")
subprocess.run(f'docker exec -i goswami-db psql -U postgres -d goswami -q < work/load_{i}.sql',shell=True,check=True)
r=subprocess.run(['docker','exec','-i','goswami-db','psql','-U','postgres','-d','goswami','-A','-t','-q','-c',f"select id,length(text_ai),length(text_claude) from media where id={i}"],capture_output=True,text=True).stdout
open('work/done.txt','a').write(r)
print(r.strip(),'edits',len(log),'chunks',N)
