import numpy as np

path = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\combined_similarity_matrix.npy"
sim_matrix = np.load(path)

print(sim_matrix.shape)         # Should be (153, 153)
print(sim_matrix[:3, :3])       # Small preview
