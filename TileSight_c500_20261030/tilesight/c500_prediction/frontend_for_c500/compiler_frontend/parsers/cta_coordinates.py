"""Typed row-rasterization expressions, from the pinned public helper."""
from dataclasses import replace
from ...execution_ir.schema import Expr

def C(n):return Expr('const','i64',value=n)
def S(n):return Expr('symbol','i64',symbol=n)
def E(op,*args,dt='i64'):return Expr(op,dt,tuple(args))
def row_rasterization(grid_x,grid_y,panel_width=2):
    index=E('add',S('bx'),E('mul',S('by'),C(grid_x)));size=grid_x*grid_y;panel_size=panel_width*grid_x
    panel=E('floordiv',index,C(panel_size));offset=E('mod',index,C(panel_size));total=(size+panel_size-1)//panel_size
    stride=E('select',E('lt',E('add',panel,C(1)),C(total),dt='bool'),C(panel_width),E('floordiv',E('sub',C(size),E('mul',panel,C(panel_size))),C(grid_x)))
    col=E('floordiv',offset,stride)
    return E('select',E('ne',E('bit_and',panel,C(1)),C(0),dt='bool'),E('sub',C(grid_x-1),col),col),E('add',E('mod',offset,stride),E('mul',panel,C(panel_width)))
def substitute(expr,mapping):
    if expr.op=='symbol' and expr.symbol in mapping:return mapping[expr.symbol]
    return replace(expr,args=tuple(substitute(a,mapping) for a in expr.args))
