#!/usr/bin/env python

import argparse
from itertools import pairwise, chain
import pyscipopt as scip
from pyscipopt import quicksum
import networkx as nx
import matplotlib.pyplot as plt
import os
import tsplib95
import time


def tsp_solve(problem: tsplib95.models.Problem, starting_node: int|None = None) -> tuple[float, list]:  # returns a tuple (objective value, list of nodes in order)
    start_time = time.time() # TODO: move to outside of the function

    # create the SCIP model
    model = scip.Model("TSP")
    graph = problem.get_graph()
    n = len(graph)

    # set the starting point
    if starting_node == None:
        starting_node = min(graph.nodes)
    arcs = [(i,j) for i,j in chain(graph.edges, ((j,i) for i,j in graph.edges)) if i != j]  # both directions

    # variables
    x = {(k,j): model.addVar(vtype='B', name=f'x_{k},{j}') for (k,j) in arcs}

    y = {i: model.addVar(vtype='I', lb=2, ub=n) for i in graph.nodes if i != starting_node}
    y[starting_node] = model.addVar(vtype='I', lb=1, ub=1) # kept as a variable for consistency

    # constraints
    for i in graph.nodes:
        model.addCons(quicksum([x[k,j] for (k,j) in arcs if k==i ])==1, name=f'out/x_{i}')
        model.addCons(quicksum([x[k,j] for (k,j) in arcs if j==i ])==1, name=f'in/x_{i}')

    for (i,j) in arcs: # TODO: use filter or (x for x in ... if ...)
        if i != starting_node and j != starting_node:
            model.addCons(y[i]-y[j] + (n-1)*x[i,j] <= n-2, name=f'seq/y_{i}')

    # add objective
    model.setObjective(quicksum([graph.edges[i,j]['weight']*x[i,j] for i,j in arcs]))

    model.optimize()
    print(f"Solved after {(time.time() - start_time):.2f} seconds.")

    # extract solution
    solution = sorted(graph.nodes, key=lambda i: model.getVal(y[i]))

    return model.getObjVal(), solution


def main():
    parser = argparse.ArgumentParser(description='TSP solver using the Miller-Tucker-Zemlin algorithm')
    parser.add_argument('map', help='TSP map file')
    filename = parser.parse_args().map

    if not os.path.isfile(filename):
        raise argparse.ArgumentError(None, message=f'{filename} is not a file')

    # load TSP map
    problem = tsplib95.load(filename)

    objective, solution = tsp_solve(problem)

    # pretty print solution
    print(f"Solution with total weight {objective}:")
    for i, v in enumerate(solution):
        if i == 0:
            print(v, end="")
        else:
            print(f" -> {v}", end="")
    print(f" -> {solution[0]}")

    # draw solution
    if problem.is_depictable():
        graph = problem.get_graph()
        solution_edges = [e for e in pairwise(solution)]
        cycle_edge = (solution_edges[-1][1], solution_edges[0][0])
        solution_edges.append(cycle_edge)

        coords = problem.display_data or problem.node_coords
        # GEO coordinates are (latitude, longitude): plot longitude on the x axis
        pos = {i: (c[1], c[0]) if problem.edge_weight_type == 'GEO' else tuple(c) for i, c in coords.items()}

        figure = plt.figure()
        nx.draw(
            graph.edge_subgraph(solution_edges), ax=figure.add_subplot(), with_labels=True, pos=pos
        )
        figure.savefig("tsp_solution.png")
    else:
        print(f"Problem instance '{problem.name}' is not depictable.")

if __name__ == '__main__':
    main()
