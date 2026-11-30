import json
import tempfile
import unittest
from pathlib import Path
from prepare_proverqa import convert
from proverqa import LogicAgent, LabelJudge, extract_label, load_rows, input_hash, PLANNER, GENERATOR, VERIFIER
from run_proverqa import restore_predictions, metrics, parser


def row(idx='easy_0', level='easy'):
    return {'id':idx,'dataset':'ProverQA','difficulty':level,'source_split':level,
            'question':'Context: Someone is kind. Question: Are they kind? Options: A) True B) False C) Uncertain',
            'answers':['A']}


class FakeModel:
    def __init__(self):
        self.calls=[]
    def generate(self, system, user, adapter=False, temperature=0):
        self.calls.append((system,user,adapter))
        if system==PLANNER:
            return '{"tool":"reason","instruction":"check the conclusion"}',[1],[2]
        if system==VERIFIER:
            return '{"done":true,"feedback":"entailed"}',[1],[2]
        if system==GENERATOR:
            return 'A',[1],[2]
        return 'The conclusion follows from the premise.',[1],[2]


class ProverTests(unittest.TestCase):
    def test_labels(self):
        for text in ['A','(A)','A) True','{"answer":"A"}','Final answer: A','The correct option is: A.']:
            self.assertEqual(extract_label(text),'A',text)
        for text in ['Alice is kind','A or B','True','A) False','Final answer: A\nFinal answer: B','{"reasoning":"A"}']:
            self.assertIsNone(extract_label(text),text)
        self.assertEqual(LabelJudge().score('q','Alice',['A']),0)

    def test_train_and_eval_schema(self):
        instruction='Context:\nAda is kind.\n\nQuestion: Is Ada kind?\n\nOptions:\nA) True\nB) False\nC) Uncertain\n'
        train=convert({'instruction':instruction,'output':json.dumps({'reasoning':'SECRET_GOLD','answer':'A'}),
                       'system':'Do not copy this', 'input':'ignored'},0,'train')
        evaluation=convert({'context':'Ada is kind.','question':'Is Ada kind?',
            'options':['A) True','B) False','C) Uncertain'],'answer':'A','reasoning':'SECRET_GOLD'},0,'easy')
        self.assertEqual(train['question'],evaluation['question'])
        self.assertNotIn('SECRET_GOLD',json.dumps(train))
        self.assertEqual(train['answers'],['A'])
        binary=convert({'instruction':instruction.replace('C) Uncertain\n',''),
                        'output':'{"reasoning":"line1\nline2","answer":"B"}'},1,'train')
        self.assertEqual(binary['answers'],['B'])
        self.assertNotIn('C) Uncertain',binary['question'])
        empty=convert({'context':'','question':'Is Ada kind?','options':['A) True','B) False','C) Uncertain'],
                       'answer':'C'},1,'easy')
        self.assertTrue(empty['question'].startswith('Context:\n\n'))

    def test_agent_roles(self):
        m=FakeModel()
        q=row()['question']
        t=LogicAgent(m).run(q,True,.5)
        self.assertEqual(t.answer,'A')
        self.assertEqual(len(t.decisions),1)
        for system,user,adapter in m.calls:
            self.assertIn(q,user)
            self.assertEqual(adapter,system==PLANNER)
            self.assertNotIn('SECRET_GOLD',user)

    def test_resume_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'predictions.jsonl'
            gold=row()
            saved={**gold,'prediction':'A','parsed_label':'A','score':1.0}
            p.write_text(json.dumps(saved)+'\n{"unfinished":')
            restored=restore_predictions(p,[gold,row('easy_1')])
            self.assertEqual(len(restored),1)
            self.assertEqual(len(p.read_text().splitlines()),1)
            corrupted={**saved,'score':0}
            original=json.dumps(corrupted)+'\n'
            p.write_text(original)
            with self.assertRaises(ValueError):
                restore_predictions(p,[gold])
            self.assertEqual(p.read_text(),original)

    def test_leakage_guard_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'x.jsonl'
            p.write_text(json.dumps({**row(),'reasoning':'gold'})+'\n')
            with self.assertRaises(ValueError):load_rows(p)
            p.write_text((json.dumps(row())+'\n')*2)
            with self.assertRaises(ValueError):load_rows(p)

    def test_difficulty_metrics(self):
        args=parser().parse_args(['evaluate','--mode','direct','--label','direct'])
        records=[{**row(),'score':1,'parsed_label':'A'},
                 {**row('hard_0','hard'),'score':0,'parsed_label':None}]
        m=metrics(args,records,{'data_sha256':'test'})
        self.assertEqual(m['accuracy_percent'],50)
        self.assertEqual(m['invalid_count'],1)
        self.assertEqual(m['by_difficulty']['hard']['n'],1)


if __name__=='__main__':
    unittest.main()
