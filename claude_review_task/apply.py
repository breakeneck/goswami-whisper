import sys, json, os
# usage: apply.py ID CHUNK  (reads pairs python literal from stdin: [(old,new[,n])...])
i, n = sys.argv[1], sys.argv[2]
t = open(f'work/{i}.c{n}.txt').read()
pairs = eval(sys.stdin.read())
log = []
for p in pairs:
    old, new = p[0], p[1]; cnt = p[2] if len(p) > 2 else 1
    if cnt == -1:
        assert t.count(old) >= 1, old; cnt = t.count(old)
    assert t.count(old) == cnt, (old, t.count(old))
    t = t.replace(old, new)
    log.append({'chunk': int(n), 'old': old, 'new': new, 'count': cnt})
open(f'work/{i}.o{n}.txt', 'w').write(t)
json.dump(log, open(f'work/{i}.log{n}.json', 'w'), ensure_ascii=False)
print('ok', len(pairs), 'edits')
