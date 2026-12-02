import difflib, json, re, glob, collections
ids=[l.split('|')[0].strip() for l in open('work/done.txt') if l.strip()]
rows=[];tot=[0,0,0];ex=collections.defaultdict(list);
def cls(o,n):
    ow,nw=o.split(),n.split()
    if re.sub(r'[\W_]','',o).lower()==re.sub(r'[\W_]','',n).lower(): return 'пунктуація/регістр'
    if not nw: return 'видалення'
    if not ow: return 'вставка'
    if len(nw)>len(ow)+2: return 'вставка'
    if len(ow)>len(nw)+2: return 'видалення'
    if any(c.isupper() for c in o[1:]+n[1:]) or '-' in o+n or re.search(r'[хйшщ]{1}',n) and re.search(r'(ш?ри|ш?рила|ам\b|ха|кришн|чайтан|гауранг|нитьянанд|вриндав|бхакт|госвам)',(o+n).lower()): return "імена/терміни"
    return 'слово/форма'
for i in ids:
    ai=open(f'work/{i}.ai.txt').read(); cl=open(f'work/{i}.claude.txt').read()
    ow,fw=ai.split(),cl.split()
    sm=difflib.SequenceMatcher(None,ow,fw,autojunk=False)
    ops=[o for o in sm.get_opcodes() if o[0]!='equal']
    ch=sum(max(i2-i1,j2-j1) for t,i1,i2,j1,j2 in ops)
    ch_=len(glob.glob(f'work/{i}.c[0-9]*.txt'))
    rows.append((i,len(ow),ch,100*ch/len(ow),len(ops),ch_))
    tot[0]+=len(ow);tot[1]+=ch;tot[2]+=len(ops)
    for t,i1,i2,j1,j2 in ops:
        o=' '.join(ow[i1:i2]);n=' '.join(fw[j1:j2]);k=cls(o,n)
        ctx=' '.join(ow[max(0,i1-3):i1])
        if len(ex[k])<5 and i in ids[:12]: ex[k].append(f'«{ctx} [{o}]» → «[{n}]»')
    log=json.load(open(f'changes/{i}.json'))
out=['# Звіт: Claude-вичитка `text_ai` → `text_claude`','','| id | слів | змінено слів | % | правок (opcodes≠equal) | шматків |','|---|---|---|---|---|---|']
for r in rows: out.append(f'| {r[0]} | {r[1]} | {r[2]} | {r[3]:.2f} | {r[4]} | {r[5]} |')
out+=['',f'**Разом:** слів {tot[0]}, змінено слів {tot[1]}, {100*tot[1]/tot[0]:.2f} %, правок {tot[2]}','','## Приклади за типом (авто-класифікація)']
for k,v in ex.items():
    out.append(f'### {k}'); out+= [f'- {x}' for x in v]
out+=['','## Змістові інверсії (правки, що змінили сенс, вручну відмічено під час вичитки)',
'- 6013: «Если было иллюзорно» → «Если бы оно было иллюзорно» (граматика, не інверсія)',
'- 4988: «в материальном мире все должно быть застывшим» → «в духовном мире все должно быть застывшим»',
'- 4988: «И человек становится атрибутом Бога» → «А человек должен становиться атрибутом Бога»',
'- 3845: «Не очень сложно. Мы все знаем, как сложно» → «Не очень просто. Мы все знаем, как сложно»',
'- 596: «И освобождение – это путь праврити» → «…путь нивритти»',
'- 1597: «Кришна на меня очень счастлив того, что я делаю» → «Кришна не очень счастлив тем, что я делаю»',
'- 4179: «Хари Чайтаньи Махапрабу в конце концов понял» → «Брахман в конце концов понял»']
open('REPORT.md','w').write('\n'.join(out))
print('\n'.join(out[:20]))
