import unittest

from recursive_mas import metrics
from recursive_mas.metrics_v2 import score_math as score_math_v2


class ScopedMathTests(unittest.TestCase):
    def score(self, answer, gold):
        return score_math_v2(answer, gold)

    def test_exact_values_across_the_frozen_format_families(self):
        equal = [
            (r'\frac34', '0.75'), (r'\frac{12}4', '3'), (r'2\frac{1}{4}', '9/4'),
            (r'1,\!024', '1024'), (r'2\sqrt{8}', r'4\sqrt{2}'),
            (r'\sqrt{2}\sqrt{3}', r'\sqrt{6}'), (r'\pi/3 + \pi/6', r'\pi/2'),
            ('(2+3i)(2-3i)', '13'), ('x(x+2)+1', 'x^2+2x+1'),
            (r'2/\pi + 1/\pi', r'\frac{3}{\pi}'), (r'11\sqrt2', r'11\sqrt{2}'),
            ('2x - 12 = 0', 'x=6'), (r'\cot (2x)', r'\cot(2*x)'),
            ('0041_{8}', '41_8'), (r'30^\circ', r'30\text{ degrees}'),
            (r'\$2.50', r'\$5/2'), (r'5\mbox{ inches}^2', r'5\text{square inches}'),
            (r'5\text{cm}^{2}', r'5\mbox{ cm}^2'),
            (r'\text{Ada Lovelace}', r'\mbox{Ada   Lovelace}'),
            (r'\left(1, \frac{3}{4}\right)', '(1,0.75)'), ('4, 5, 6', '4,5,6'),
            (r'(-\infty,3)\cup[3,7)', r'(-\infty,7)'),
            (r't\in[1,2)', r't\in[1,2)'),
            (r'\{2,1\pm\sqrt{5}\}', r'\{1-\sqrt{5},2,1+\sqrt{5}\}'),
            (r'\begin{pmatrix}1/2&3\\4&5\end{pmatrix}', r'\begin{bmatrix}0.5&3\\4&5\end{bmatrix}'),
        ]
        for answer, gold in equal:
            with self.subTest(answer=answer, gold=gold):
                score = self.score(answer, gold)
                self.assertEqual((score.correct, score.prediction_status, score.gold_status), (True, 'ok', 'ok'))

    def test_inequality_requires_correct_domains_and_structure(self):
        different = [
            ('-1.2','-1.9'), ('41_8', '33'), ('41_8', '33_{10}'),
            (r'90^\circ', '90'), (r'\$2', '2'), (r'5\text{feet}', r'5\text{inches}'),
            (r'\text{Ada}', r'\text{Adam}'), ('(1,2)', '(2,1)'), ('1,2,3', '2,1,3'),
            ('[1,2)', '(1,2)'), (r'(0,1)\cup(1,2)', '(0,2)'),
            (r'\{1,2\}', '(1,2)'), (r't\in[1,2)', r'x\in[1,2)'),
            ('x^2=4', 'x=2'), (r'\sqrt{2}', '1.41421356237'), ('1+i','1-i'),
            (r'\begin{pmatrix}1&2\\3&4\end{pmatrix}', r'\begin{pmatrix}1&3\\2&4\end{pmatrix}'),
            (r'\begin{pmatrix}1&2\end{pmatrix}', '(1,2)'),
        ]
        for answer, gold in different:
            with self.subTest(answer=answer, gold=gold):
                score = self.score(answer, gold)
                self.assertFalse(score.correct)
                self.assertEqual((score.prediction_status, score.gold_status), ('ok', 'ok'))

    def test_fail_closed_on_unknown_domains_ambiguous_and_unbounded_forms(self):
        for answer in (r'\boxed{1}\boxed{2}', r'\boxed{1}+2', r'\input{/etc/passwd}', '1/0',
                       'x/x', 'x^(-1)', r'\sqrt{-2}', r'\sqrt{z}', '8_8',
                       r'5\text{cm}^{2', '1/2x',
                       r'\begin{pmatrix}1&2\\3\end{pmatrix}', r'\{1\pm2\pm3\}',
                       r'\cot x-\cot x', 'x^257', ('(' * 40) + '1' + (')' * 40), '1'*1025):
            with self.subTest(answer=answer):
                score = self.score(answer, '1')
                self.assertFalse(score.correct)
                self.assertNotEqual(score.prediction_status, 'ok')

    def test_v1_remains_scalar_only(self):
        verdict = metrics.score_math(r'\frac34', '3/4')
        self.assertEqual((verdict.correct, verdict.prediction_status), (False, 'unsupported'))
        self.assertTrue(metrics.score_math(r'\frac{3}{4}', '3/4').correct)


if __name__ == '__main__':
    unittest.main()
