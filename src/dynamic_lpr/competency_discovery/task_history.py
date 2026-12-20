"""Build frozen KT history from task records with optional concept lists."""
from ..history import Interaction


def task_prefix(task, question_kcs=None):
    questions=list(task.questions)
    responses=list(task.responses)
    if len(questions)!=len(responses):
        raise ValueError("Unaligned task questions/responses")
    concepts=getattr(task,"concepts",None)
    if concepts is None:
        if question_kcs is None:
            raise ValueError("Task has no concepts; supply question_kc.json")
        missing=[str(q) for q in questions if str(q) not in question_kcs]
        if missing:
            raise ValueError("History questions missing KC mapping: "+str(missing[:5]))
        concepts=[question_kcs[str(q)] for q in questions]
    if len(concepts)!=len(questions):
        raise ValueError("Unaligned task concept lists")
    def normalize(k):
        return "KC:"+str(k).removeprefix("KC:")
    result=[]
    for i,(q,ks,y) in enumerate(zip(questions,concepts,responses)):
        if not isinstance(ks,(list,tuple)) or not ks:
            raise ValueError("Empty or invalid KC list for question "+str(q))
        if y not in (0,1,False,True):
            raise ValueError("Invalid response for question "+str(q))
        result.append(Interaction("Q:"+str(q),tuple(normalize(k) for k in ks),bool(y),i))
    return tuple(result)
