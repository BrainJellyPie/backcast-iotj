from t_def3 import *
for r,w in ((24,7),(16,7),(8,7),(16,4),(24,2),(16,2),(8,2)): test('few r%d w%d'%(r,w),FewNumbers(r,w))
test('hold4',Hold(4));test('hold2',Hold(2));test('few r24 w4',FewNumbers(24,4));test('few r16 w1',FewNumbers(16,1));test('few r8 w1',FewNumbers(8,1))
