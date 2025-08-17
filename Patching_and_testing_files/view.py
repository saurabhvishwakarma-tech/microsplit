import numpy as np
sim = np.load("parsers\phase2_graph_builder\output\combined_similarity_matrix.npy")
print(sim.shape)
print("Max sim:", np.max(sim))
print("Min sim:", np.min(sim))
print("Mean sim:", np.mean(sim))
