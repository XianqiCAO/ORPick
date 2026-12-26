"""Versioned JSON inputs for known mathematical structures and generic MILP.

Schemas describe business constraints; these fields are never hyperparameters.
All cross-field dimensions and index conventions are checked before building.
"""
from decimal import Decimal
from fractions import Fraction
from graphlib import CycleError, TopologicalSorter
import json
import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, model_validator

Number=StrictInt|StrictFloat
Nonnegative=Annotated[Number,Field(ge=0)]
Positive=Annotated[Number,Field(gt=0)]
Count=Annotated[int,Field(gt=0)]
NonnegativeInt=Annotated[int,Field(ge=0)]


class DataModel(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False,validate_default=True)


def shape(matrix,rows,columns,label):
    if len(matrix)!=rows or any(len(r)!=columns for r in matrix):raise ValueError(f'{label} must be {rows} by {columns}')


def length(values,size,label):
    if len(values)!=size:raise ValueError(f'{label} must have {size} entries')


class LotData(DataModel):
    items:Count
    periods:Count
    resources:Count
    setup_cost:list[Positive]
    holding_cost:list[Positive]
    overtime_cost:list[Positive]
    lead_time:list[Nonnegative]
    initial_inventory:list[Nonnegative]
    bom:list[list[Nonnegative]]
    demand:list[list[Nonnegative]]
    production_capacity:list[list[Nonnegative]]
    setup_capacity:list[list[Nonnegative]]
    capacity:list[list[Nonnegative]]

    @model_validator(mode='after')
    def dimensions(self):
        N,T,R=self.items,self.periods,self.resources
        for key in ('setup_cost','holding_cost','lead_time','initial_inventory'):length(getattr(self,key),N,key)
        length(self.overtime_cost,R,'overtime_cost')
        for key,a,b in [('bom',N,N),('demand',N,T),('production_capacity',R,N),('setup_capacity',R,N),('capacity',R,T)]:shape(getattr(self,key),a,b,key)
        # The packaged source formulation intentionally declares this scope.
        if any(self.lead_time) or any(self.initial_inventory):raise ValueError('this MLCLSP structure requires explicitly zero lead times and initial inventories')
        if any(sum(self.production_capacity[r][i]>0 for r in range(R))!=1 for i in range(N)):
            raise ValueError('source MLCLSP structure assigns each product to exactly one production resource')
        pending=set(range(N));order=[]
        while pending:
            ready=[i for i in pending if all(self.bom[j][i]==0 or j not in pending for j in range(N))]
            if not ready:raise ValueError('BOM must be acyclic')
            pending.difference_update(ready);order.extend(ready)
        if not any(any(r) for r in self.demand):raise ValueError('source MLCLSP structure requires positive aggregate demand')
        return self


class GraphData(DataModel):
    nodes:Count
    edges:list[tuple[int,int]]
    weights:list[Number|str]

    @model_validator(mode='after')
    def dimensions(self):
        length(self.weights,self.nodes,'weights')
        if any(not 1<=a<b<=self.nodes for a,b in self.edges):raise ValueError('MWCS edges use 1-based nodes with tail < head')
        if len(set(self.edges))!=len(self.edges):raise ValueError('duplicate undirected edge')
        for w in self.weights:
            try:
                v=Decimal(str(w))
                if not v.is_finite() or not math.isfinite(float(v)) or Decimal(str(float(v)))!=v:raise ValueError()
            except Exception as exc:raise ValueError('node weights must be losslessly representable finite decimal numbers') from exc
        return self


class BatchJob(DataModel):
    id:Count
    family:Count
    processing:Count
    release:NonnegativeInt
    due:NonnegativeInt
    weight:str

    @model_validator(mode='after')
    def weight_domain(self):
        try:
            w=Decimal(self.weight)
            if not w.is_finite() or w<0 or w*100!=int(w*100):raise ValueError()
        except Exception as exc:raise ValueError('weight is a nonnegative exact decimal string with at most two decimal places') from exc
        return self


class BatchData(DataModel):
    machines:Count
    max_batch_size:Count
    jobs:Annotated[list[BatchJob],Field(min_length=1)]

    @model_validator(mode='after')
    def dimensions(self):
        if [j.id for j in self.jobs]!=list(range(1,len(self.jobs)+1)):raise ValueError('jobs must be ordered with contiguous 1-based ids')
        families={}
        for j in self.jobs:
            if j.family in families and families[j.family]!=j.processing:raise ValueError('all jobs of a family must have the same processing time')
            families[j.family]=j.processing
        return self


class AssignmentData(DataModel):
    n_clients:Count
    n_servers:Count
    linear_costs:list[list[Number]]
    quadratic_costs:list[tuple[int,int,int,int,Number]]

    @model_validator(mode='after')
    def dimensions(self):
        shape(self.linear_costs,self.n_clients,self.n_servers,'linear_costs')
        if any(not (0<=i<self.n_clients and 0<=k<self.n_clients and 0<=j<self.n_servers and 0<=l<self.n_servers) for i,j,k,l,c in self.quadratic_costs):
            raise ValueError('pair-cost indices are 0-based clients and servers')
        return self


class CutProduct(DataModel):
    id:NonnegativeInt
    length:Positive
    demand:Count


class CutData(DataModel):
    machine_length:Positive
    num_patterns:Count
    cost_setup_pattern:Nonnegative
    cost_repetition:Positive
    products:Annotated[list[CutProduct],Field(min_length=1)]

    @model_validator(mode='after')
    def dimensions(self):
        if [p.id for p in self.products]!=list(range(len(self.products))):raise ValueError('products use ordered contiguous 0-based ids')
        if any(p.length>self.machine_length for p in self.products):raise ValueError('product length exceeds machine length')
        return self


class LocationData(DataModel):
    customers:Count
    depots:Count
    coordinates:list[tuple[int,int]]
    vehicle_capacity:Count
    depot_capacity:list[Count]
    demand:list[Count]
    opening_cost:list[NonnegativeInt]
    route_cost:NonnegativeInt
    distance_flag:Literal[0]

    @model_validator(mode='after')
    def dimensions(self):
        length(self.coordinates,self.customers+self.depots,'coordinates (depots first)')
        length(self.demand,self.customers,'demand');length(self.depot_capacity,self.depots,'depot_capacity')
        length(self.opening_cost,self.depots,'opening_cost')
        return self


class CoverData(DataModel):
    costs:Annotated[list[NonnegativeInt],Field(min_length=1)]
    demand:Annotated[list[Count],Field(min_length=1)]
    rows:list[list[NonnegativeInt]]
    groups:list[NonnegativeInt]
    limits:Annotated[list[NonnegativeInt],Field(min_length=1)]

    @model_validator(mode='after')
    def dimensions(self):
        length(self.rows,len(self.demand),'rows');length(self.groups,len(self.costs),'groups')
        if any(g>=len(self.limits) for g in self.groups):raise ValueError('GUB group index outside limits')
        if any(len(r)!=len(set(r)) or any(j>=len(self.costs) for j in r) for r in self.rows):raise ValueError('cover rows contain duplicate or out-of-range 0-based column indices')
        return self


class HubData(DataModel):
    n:Count
    c:list[list[Nonnegative]]
    w:list[list[Nonnegative]]
    p:Count
    q:NonnegativeInt
    coef:Annotated[list[Nonnegative],Field(min_length=3,max_length=3)]
    variant:Literal['incomplete']

    @model_validator(mode='after')
    def dimensions(self):
        shape(self.c,self.n,self.n,'c');shape(self.w,self.n,self.n,'w')
        if self.p>self.n or self.q>self.p*(self.p-1)//2:raise ValueError('hub or undirected hub-link count outside valid range')
        return self


class TreeData(DataModel):
    n:Count
    root:NonnegativeInt
    hops:NonnegativeInt
    revenues:list[Number]
    edges:list[tuple[int,int,Positive]]
    budget:Nonnegative

    @model_validator(mode='after')
    def dimensions(self):
        length(self.revenues,self.n,'revenues')
        if self.root>=self.n:raise ValueError('root index outside 0-based nodes')
        pairs=[tuple(sorted((a,b))) for a,b,c in self.edges]
        if any(not 0<=a<self.n or not 0<=b<self.n or a==b for a,b,c in self.edges) or len(set(pairs))!=len(pairs):raise ValueError('invalid or duplicate undirected edge')
        return self


class UnionData(DataModel):
    profits:Annotated[list[NonnegativeInt],Field(min_length=1)]
    weights:Annotated[list[NonnegativeInt],Field(min_length=1)]
    sets:list[list[NonnegativeInt]]
    capacity:NonnegativeInt

    @model_validator(mode='after')
    def dimensions(self):
        length(self.sets,len(self.profits),'sets')
        if any(len(s)!=len(set(s)) or any(j>=len(self.weights) for j in s) for s in self.sets):raise ValueError('item sets contain duplicate or out-of-range 0-based element indices')
        return self


class ControlScene(DataModel):
    initial:Annotated[list[Nonnegative],Field(min_length=1)]
    reward:list[Annotated[Number,Field(ge=0,le=1)]]
    matrices:Annotated[list[list[list[Nonnegative]]],Field(min_length=1)]
    horizon:Count
    minimum_dwell:Count
    max_switches:NonnegativeInt
    mode_time_caps:list[NonnegativeInt]
    state_bounds:list[list[tuple[Nonnegative,Nonnegative]]]|None=None

    @model_validator(mode='after')
    def dimensions(self):
        n=len(self.initial);length(self.reward,n,'reward');length(self.mode_time_caps,len(self.matrices),'mode_time_caps')
        if abs(sum(self.initial)-1)>1e-9:raise ValueError('initial must be a probability vector')
        for A in self.matrices:
            shape(A,n,n,'transition matrix')
            if any(abs(sum(A[i][j] for i in range(n))-1)>1e-9 for j in range(n)):raise ValueError('transition matrices must be column stochastic')
        if self.state_bounds is not None:
            shape(self.state_bounds,self.horizon+1,n,'state_bounds')
            if any(lo>hi or hi>1 for line in self.state_bounds for lo,hi in line):raise ValueError('state corridor bounds must satisfy 0<=lo<=hi<=1')
        return self


class ControlData(DataModel):
    scenarios:Annotated[list[ControlScene],Field(min_length=1)]
    objective:Literal['worst','expected']

    @model_validator(mode='after')
    def dimensions(self):
        first=self.scenarios[0]
        if any(s.horizon!=first.horizon or len(s.matrices)!=len(first.matrices) for s in self.scenarios):raise ValueError('all scenarios must share horizon and mode alphabet')
        return self


class LinearData(DataModel):
    model:dict


class ConflictingKnapsackData(DataModel):
    profits: list[Positive]
    weights: list[NonnegativeInt]
    capacity: NonnegativeInt
    edges: list[tuple[NonnegativeInt, NonnegativeInt]]

    @model_validator(mode='after')
    def dimensions(self):
        n = len(self.profits)
        if not n or len(self.weights) != n:
            raise ValueError('Conflicting knapsack requires matching nonempty profit and weight vectors')
        if any(not u < v < n for u, v in self.edges) or len(set(self.edges)) != len(self.edges):
            raise ValueError('Conflict edges must be distinct, with 0 <= u < v < item count')
        return self


class RobustKnapsackData(DataModel):
    profits: list[Positive]
    nominal_weights: list[NonnegativeInt]
    maximum_weights: list[NonnegativeInt]
    capacity: NonnegativeInt
    gamma: NonnegativeInt

    @model_validator(mode='after')
    def dimensions(self):
        n = len(self.profits)
        if not n or len(self.nominal_weights) != n or len(self.maximum_weights) != n:
            raise ValueError('Robust knapsack requires three aligned nonempty item vectors')
        if any(a > b for a, b in zip(self.nominal_weights, self.maximum_weights)):
            raise ValueError('Maximum weight must be at least the nominal weight')
        return self


class Configuration(DataModel):
    profit: StrictInt
    resources: list[NonnegativeInt]


class MultipleChoiceKnapsackData(DataModel):
    groups: list[list[Configuration]]
    capacities: list[NonnegativeInt]

    @model_validator(mode='after')
    def dimensions(self):
        if not self.capacities or not self.groups or not all(self.groups):
            raise ValueError('Multiple-choice knapsack requires nonempty groups and capacities')
        if any(len(a.resources) != len(self.capacities) for group in self.groups for a in group):
            raise ValueError('Every configuration must supply every resource requirement')
        return self


def validate_precedence(successors, n):
    if len(successors) != n or any(len(set(edges)) != len(edges) for edges in successors):
        raise ValueError('Expected one successor list per job, without duplicate edges')
    if any(j >= n for edges in successors for j in edges):
        raise ValueError('Successor outside the job range')
    try:
        tuple(TopologicalSorter(dict(enumerate(successors))).static_order())
    except CycleError as exc:
        raise ValueError('Job precedence must be acyclic') from exc


class ScheduleMode(DataModel):
    duration: NonnegativeInt
    resources: list[NonnegativeInt]


class ResourceInvestmentData(DataModel):
    modes: list[list[ScheduleMode]]
    successors: list[list[NonnegativeInt]]
    costs: list[Positive]
    renewable: NonnegativeInt
    due: Count
    tardiness_cost_retained: NonnegativeInt

    @model_validator(mode='after')
    def dimensions(self):
        validate_precedence(self.successors, len(self.modes))
        if not self.costs or not self.modes or not all(self.modes) or self.renewable > len(self.costs):
            raise ValueError('Expected nonempty modes and an explicit renewable resource partition')
        if any(len(a.resources) != len(self.costs) for modes in self.modes for a in modes):
            raise ValueError('Every mode must supply every resource requirement')
        return self


class ResourceScheduleData(DataModel):
    jobs: list[ScheduleMode]
    successors: list[list[NonnegativeInt]]
    capacities: list[NonnegativeInt]

    @model_validator(mode='after')
    def dimensions(self):
        validate_precedence(self.successors, len(self.jobs))
        if not self.capacities or not self.jobs or any(len(a.resources) != len(self.capacities) for a in self.jobs):
            raise ValueError('Every job must supply every resource requirement')
        if self.jobs[-1].duration or [i for i, edges in enumerate(self.successors) if not edges] != [len(self.jobs)-1]:
            raise ValueError('The last job must be the unique zero-duration project sink')
        return self


class PremarshallingData(DataModel):
    capacity: Count
    stacks: list[list[Count]]

    @model_validator(mode='after')
    def dimensions(self):
        if not self.stacks or any(len(stack) > self.capacity for stack in self.stacks):
            raise ValueError('The initial bay must have stacks within the original capacity')
        return self


class CoordinateTourData(DataModel):
    coords: list[tuple[Number, Number]] = Field(min_length=2, max_length=20_000)
    edge_weight_type: Literal['EUC_2D', 'ATT', 'CEIL_2D']

    @model_validator(mode='after')
    def distance_range(self):
        if any(abs(v) > 1e12 for point in self.coords for v in point):
            raise ValueError('TSPLIB coordinate exceeds supported numeric range')
        x, y = zip(*self.coords)
        if len(x) * (math.hypot(max(x)-min(x), max(y)-min(y)) + 1) >= 2**53:
            raise ValueError('TSPLIB tour costs exceed exact float objective range')
        return self


INPUT_MODELS={'mlclsp':LotData,'mwcs':GraphData,'batch':BatchData,'qsap':AssignmentData,'cut':CutData,
              'clrp':LocationData,'gub':CoverData,'hub':HubData,'stprbh':TreeData,'sukp':UnionData,
              'control':ControlData,'linear_model':LinearData,'kpcg':ConflictingKnapsackData,
              'rkp':RobustKnapsackData,'mmkp':MultipleChoiceKnapsackData,'mrip':ResourceInvestmentData,
              'rcpsp':ResourceScheduleData,'cpmp':PremarshallingData,'tsp':CoordinateTourData}


class InstanceInput(DataModel):
    schema_version:Literal['orpick-instance-v1']='orpick-instance-v1'
    family:Literal['mlclsp','mwcs','batch','qsap','cut','clrp','gub','hub','stprbh','sukp','control',
                   'linear_model','kpcg','rkp','mmkp','mrip','rcpsp','cpmp','tsp']
    instance_id:str='anonymous'
    data:dict


def validate_input(value):
    # Always use JSON validation semantics: arrays remain portable across API,
    # Python and CLI; Python objects/callbacks are never accepted as input data.
    raw=json.dumps(value,allow_nan=False)
    envelope=InstanceInput.model_validate_json(raw)
    data=INPUT_MODELS[envelope.family].model_validate_json(json.dumps(envelope.data,allow_nan=False)).model_dump(mode='json')
    return envelope.family,data,envelope.instance_id


def input_schemas():
    return {family:model.model_json_schema() for family,model in INPUT_MODELS.items()}
