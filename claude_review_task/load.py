import sys
i=int(sys.argv[1])
t=open(f'claude_review_task/work/{i}.claude.txt').read()
assert '$CLAUDE$' not in t
open('claude_review_task/work/load.sql','w').write(f"UPDATE media SET text_claude = $CLAUDE${t}$CLAUDE$ WHERE id = {i};\n")
