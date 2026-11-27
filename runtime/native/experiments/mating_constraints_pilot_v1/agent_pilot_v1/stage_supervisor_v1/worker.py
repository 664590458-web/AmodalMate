import argparse
import os
from pathlib import Path
import sys

from paths import AGENT, LIBRARY, PROJECT, load, read, save


def setup(root,allow_b):
    os.environ['INTERFACE_CASE_ROOT']=str(root)
    sys.path[:0]=[str(PROJECT/'vendor/python'),str(PROJECT/'vendor/mm'),str(PROJECT/'vendor/trellis2'),str(LIBRARY)]
    from worker_paths import outside_workspace, private_file, private_roots
    denied = private_roots()
    def audit(event,arguments):
        if event!='open' or not arguments or not isinstance(arguments[0],(str,bytes,os.PathLike)):
            return
        path=Path(os.fsdecode(arguments[0])).resolve()
        if {'scoring_only','selection_private','screening_only','delivery','review'}.intersection(path.parts) or private_file(path, denied):
            raise PermissionError('GT/CAD/score forbidden')
        if not allow_b and path.name.startswith('B_'):
            raise PermissionError('B forbidden before A review')
        flags=arguments[2] if len(arguments)>2 else 0
        if flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):
            if outside_workspace(path, root):
                raise PermissionError('Writes outside isolated version')
    sys.addaudithook(audit)
    common=load('common',LIBRARY/'common.py')
    return common


def main(job):
    settings=read(job)
    root=Path(settings['root'])
    stage=settings['stage']
    common=setup(root,stage in ('repair','assembly'))
    result={}
    try:
        if settings['operation']=='known':
            from geometry_ops import known
            result=known(root,settings['method'],settings['parameters'],stage)
        elif stage in ('mm','trellis'):
            import generation
            getattr(generation,stage)(root,settings['parameters'])
        elif stage=='cleanup':
            load('stage_cleanup',LIBRARY/'clean_mesh.py').main('G4')
        elif stage=='scale':
            load('stage_scale',LIBRARY/'scale.py').scale_stage()
        elif stage=='solid':
            pipeline=load('supervisor_pipeline',PROJECT/'experiments/short_prompt_full_v1/scripts/pipeline.py')
            pipeline.ROOT=root
            pipeline.EXPERIMENT=root.parent
            pipeline.configure=lambda:common
            pipeline.repair()
        elif stage=='candidates':
            from geometry_ops import localized
            result=localized(root,'prepare_existing')
        elif stage=='repair':
            from geometry_ops import repair
            result=repair(root)
        elif stage=='assembly':
            from geometry_ops import assemble
            result=assemble(root)
        else:
            raise ValueError('No execution adapter for stage')
        save(root/'worker_result.json',dict(completed=True,result=result))
    except Exception as error:
        save(root/'worker_result.json',dict(completed=False,error_type=type(error).__name__,reason=str(error)[:2000]))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--job',type=Path,required=True)
    main(parser.parse_args().job)
