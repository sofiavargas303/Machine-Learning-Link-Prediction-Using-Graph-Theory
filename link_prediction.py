import networkx as nx
import numpy as np
from sklearn.linear_model import LogisticRegression

def buildGraph():
    G = nx.Graph()

    edges = [
        ("Sofia","Ana"),
        ("Sofia","Luis"),
        ("Ana","Mia"),
        ("Luis","Jake"),
        ("Mia","Emma"),
        ("Jake","Emma")
    ]

    G.add_edges_from(edges)
    return G

def computeFeatures(G, u, v):
    mutual = len(list(nx.common_neighbors(G, u, v)))
    deg_u = len(list(G.neighbors(u)))
    deg_v = len(list(G.neighbors(v)))

    return [mutual, deg_u, deg_v]

def buildDataset(G):
    X = []
    y = []

    nodes = list(G.nodes())

    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            u = nodes[i]
            v = nodes[j]

            features = computeFeatures(G, u, v)
            X.append(features)

            if G.has_edge(u, v):
                y.append(1)
            else:
                y.append(0)

    return np.array(X), np.array(y)

def main():
    G = buildGraph()

    X, y = buildDataset(G)

    model = LogisticRegression()
    model.fit(X, y)

    print("MODEL TRAINED")
    print("\nPREDICTING NEW FRIENDSHIPS\n")

    nodes = list(G.nodes())

    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            u = nodes[i]
            v = nodes[j]

            if not G.has_edge(u, v):
                features = np.array(computeFeatures(G, u, v)).reshape(1, -1)
                prob = model.predict_proba(features)[0][1]

                if prob > 0.5:
                    print(u, "AND", v, "LIKELY FRIENDS:", round(prob, 3))

if __name__ == "__main__":
    main()
