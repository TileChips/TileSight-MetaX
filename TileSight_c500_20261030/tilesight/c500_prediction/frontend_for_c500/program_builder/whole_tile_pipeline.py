"""Explicit switch from the published ideal bound to whole-tile stage hypothesis."""
import ast

def export_program(source):
    tree=ast.parse(source);seen=[]
    class Switch(ast.NodeTransformer):
        def visit_Constant(self,node):
            mapping={'ideal_streaming_lower_bound':'whole_tile_three_stage_pipeline','ideal_streaming_ab':'whole_tile_pipeline_ab','c500.ideal-streaming-lower-bound/1':'c500.whole-tile-three-stage-pipeline/1'}
            if isinstance(node.value,str)and node.value in mapping:seen.append(node.value);return ast.copy_location(ast.Constant(mapping[node.value]),node)
            return node
        def visit_Name(self,node):
            if node.id=='_ideal_streaming':node.id='_whole_tile_pipeline'
            return node
        def visit_FunctionDef(self,node):
            if node.name=='_ideal_streaming':node.name='_whole_tile_pipeline'
            return self.generic_visit(node)
    tree=Switch().visit(tree);ast.fix_missing_locations(tree)
    if sorted(seen)!=sorted(['ideal_streaming_lower_bound','ideal_streaming_ab','c500.ideal-streaming-lower-bound/1']):raise ValueError('one exact published model region/declaration required')
    return ast.unparse(tree)+'\n'
