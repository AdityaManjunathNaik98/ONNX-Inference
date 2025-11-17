import torch
import torch.onnx
import os
import numpy as np


# Import your model components
from registry import create_model
from data_utils import load_graph, Formula
from mpqeutils import get_encoder, cudify

def convert_mpqe_multi_query_to_onnx(model_dir, output_path="mpqe_model_multi.onnx"):
    """
    Convert MPQE PyTorch model to ONNX format supporting multiple query types
    
    Args:
        model_dir (str): Directory containing the model files
        output_path (str): Path for the output ONNX file
    """
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create config (same as in your handler)
    config = {
        'model_name': 'mpqe',
        'embed_dim': 128,
        'depth': 0,
        'use_cuda': torch.cuda.is_available(),
        'data_dir': model_dir
    }
    
    # Create and initialize model
    model = create_model('mpqe', config)
    
    # Load graph and encoder
    graph, feature_modules, node_maps = load_graph("F:/mpqe/torchserve", embed_dim=128)
    
    if config['use_cuda']:
        features = cudify(feature_modules, node_maps)
        for key in node_maps:
            node_maps[key] = node_maps[key].cuda()
    
    out_dims = {mode: config['embed_dim'] for mode in graph.relations}
    enc = get_encoder(
        depth=config['depth'], 
        graph=graph, 
        out_dims=out_dims,
        feature_modules=feature_modules, 
        cuda=config['use_cuda']
    )
    
    # Set graph and encoder in model
    model.set_graph_and_encoder(graph, enc)
    
    # Load trained weights
    model_path = os.path.join(model_dir, "mpqe.pth")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # Define query type configurations
    query_configs = {
        "1-chain": {
            "edge_index": [[0], [1]],
            "num_edges": 1,
            "num_nodes": 2
        },
        "2-chain": {
            "edge_index": [[0, 2], [2, 1]], 
            "num_edges": 2,
            "num_nodes": 3
        },
        "3-chain": {
            "edge_index": [[0, 3, 2], [3, 2, 1]],
            "num_edges": 3, 
            "num_nodes": 4
        }
    }
    
    print("Available query configurations:")
    for qtype, config in query_configs.items():
        print(f"  {qtype}: {config}")
    
    # Use the most complex query type (3-chain) for ONNX conversion
    # This ensures the model can handle variable input sizes
    target_query_type = "3-chain"
    config = query_configs[target_query_type]
    
    print(f"\nConverting with {target_query_type} configuration...")
    
    # Create sample inputs for the most complex case
    batch_size = 2  # Keep batch_size=2 as your model expects
    n_anchors = 1   # For chain queries
    n_vars = config["num_nodes"] - n_anchors  # Variable nodes
    num_edges = config["num_edges"]
    
    # Get valid node IDs from your actual graph
    print("Getting valid node IDs from graph...")
    valid_nodes = []
    if hasattr(graph, 'full_lists') and graph.full_lists:
        # Get actual node IDs from the graph
        for mode, node_list in graph.full_lists.items():
            valid_nodes.extend(node_list[:10])  # Take first 10 from each mode
            print(f"  Mode {mode}: {len(node_list)} nodes")
    else:
        # Fallback to sequential IDs
        valid_nodes = list(range(100))
        print("  Using fallback node IDs: 0-99")
    
    # Use actual valid node IDs
    anchor_ids = torch.tensor([[valid_nodes[0]], [valid_nodes[1]]]).to(device)
    target_nodes = torch.tensor([valid_nodes[2], valid_nodes[3]]).to(device)
    var_ids = torch.randint(0, len(model.mode_ids), (n_vars,)).to(device)
    edge_index = torch.tensor(config["edge_index"], dtype=torch.long).to(device)
    edge_type = torch.randint(0, len(model.rel_ids), (num_edges,)).to(device)
    
    print(f"Using valid node IDs: anchors={anchor_ids.flatten().tolist()}, targets={target_nodes.tolist()}")
    
    print(f"Input tensor shapes for {target_query_type}:")
    print(f"  anchor_ids: {anchor_ids.shape}")
    print(f"  var_ids: {var_ids.shape}")
    print(f"  edge_index: {edge_index.shape}")
    print(f"  edge_type: {edge_type.shape}")
    print(f"  target_nodes: {target_nodes.shape}")
    
    # Create wrapper that can handle different query structures
    class MultiQueryONNXWrapper(torch.nn.Module):
        def __init__(self, original_model):
            super().__init__()
            self.model = original_model
            
        def forward(self, anchor_ids, var_ids, edge_index, edge_type, target_nodes):
            from torch_geometric.data import Data, Batch
            
            # Determine query type from edge_index shape
            num_edges = edge_index.shape[1]
            if num_edges == 1:
                formula_type = "1-chain"
                sample_rel = list(self.model.rel_ids.keys())[0]
                sample_formula = Formula("1-chain", (sample_rel,))
            elif num_edges == 2:
                formula_type = "2-chain" 
                sample_rels = list(self.model.rel_ids.keys())[:2]
                sample_formula = Formula("2-chain", tuple(sample_rels))
            elif num_edges == 3:
                formula_type = "3-chain"
                sample_rels = list(self.model.rel_ids.keys())[:3] 
                sample_formula = Formula("3-chain", tuple(sample_rels))
            else:
                raise ValueError(f"Unsupported number of edges: {num_edges}")
            
            # Create edge data
            edge_data = Data(edge_index=edge_index)
            edge_data.edge_type = edge_type
            edge_data.num_nodes = anchor_ids.shape[1] + var_ids.shape[0]
            
            # Create batch
            batch_size = anchor_ids.shape[0]
            q_graphs = Batch.from_data_list([edge_data for _ in range(batch_size)])
            q_graphs = q_graphs.to(anchor_ids.device)
            
            # Call forward_query
            return self.model.forward_query(
                sample_formula,
                [],  # Empty queries list
                target_nodes,
                anchor_ids=anchor_ids,
                var_ids=var_ids,
                q_graphs=q_graphs
            )
    
    wrapper_model = MultiQueryONNXWrapper(model)
    wrapper_model.eval()
    
    print(f"\nConverting to ONNX...")
    
    # Export with dynamic axes to support different query types
    torch.onnx.export(
        wrapper_model,
        (anchor_ids, var_ids, edge_index, edge_type, target_nodes),
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['anchor_ids', 'var_ids', 'edge_index', 'edge_type', 'target_nodes'],
        output_names=['scores'],
        dynamic_axes={
            'anchor_ids': {0: 'batch_size'},
            'edge_index': {1: 'num_edges'},  # Allow variable number of edges
            'edge_type': {0: 'num_edges'},   # Allow variable edge types
            'target_nodes': {0: 'batch_size'},
            'scores': {0: 'batch_size'}
        }
    )
    
    print(f"Multi-query ONNX model saved to: {output_path}")
    
    # Test the model with different query types
    print(f"\nTesting ONNX model with different query types...")
    import onnx
    import onnxruntime as ort
    
    # Verify ONNX model
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("✅ ONNX model verification passed!")
    
    # Test inference with different query types
    session = ort.InferenceSession(output_path)
    
    for query_type, qconfig in query_configs.items():
        print(f"\nTesting {query_type}...")
        
        # Create test inputs for this query type
        test_anchor_ids = anchor_ids.cpu().numpy()
        test_var_ids = var_ids[:qconfig["num_nodes"]-1].cpu().numpy()
        test_edge_index = torch.tensor(qconfig["edge_index"], dtype=torch.long).cpu().numpy()
        test_edge_type = edge_type[:qconfig["num_edges"]].cpu().numpy()
        test_target_nodes = target_nodes.cpu().numpy()
        
        try:
            # Pad var_ids to match the model's expected length (3)
            expected_var_len = 3
            if len(test_var_ids) < expected_var_len:
                # Pad with the last value
                padding = [test_var_ids[-1]] * (expected_var_len - len(test_var_ids))
                test_var_ids = np.concatenate([test_var_ids, padding])
            
            outputs = session.run(['scores'], {
                'anchor_ids': test_anchor_ids,
                'var_ids': test_var_ids,
                'edge_index': test_edge_index,
                'edge_type': test_edge_type,
                'target_nodes': test_target_nodes
            })
            print(f"  ✅ {query_type} test passed - output shape: {outputs[0].shape}")
        except Exception as e:
            print(f"  ❌ {query_type} test failed: {e}")
    
    return output_path

if __name__ == "__main__":
    MODEL_DIR = ""  # Your model directory
    OUTPUT_PATH = "./onnx/mpqe_model_multi.onnx"
    
    try:
        onnx_path = convert_mpqe_multi_query_to_onnx(MODEL_DIR, OUTPUT_PATH)
        print(f"\n🎉 Multi-query ONNX conversion completed!")
        print(f"📁 Model saved to: {onnx_path}")
        print(f"🔧 Update your API server to use: {onnx_path}")
    except Exception as e:
        print(f"❌ Conversion failed: {e}")
        import traceback
        traceback.print_exc()