# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Build a learned predictor that exchanges information between mesh points.

A graph describes points (nodes) and their connections (edges). A feature
is one input number: for example a point coordinate or a temperature.
This MeshGraphNet combines each point's inputs with information from
nearby points, then returns a requested number of outputs for every point.

The internal point/edge summaries are called latent vectors. Their entries
are values computed by learned transformations, without fixed physical meanings.
The consuming example supplies physical feature meanings and output names.
Tensor below means a PyTorch array; [N,F] means N rows and F columns.
"""

from typing import Tuple

import torch
import torch.nn as nn
from torch import Tensor

from .architecture import resolve_mgn_architecture


class MLP(nn.Module):
    """A small learned function that maps a row of numbers to another row.

    MLP means multilayer perceptron: a sequence of learned transformations.
    The same transformations are applied to every row of the input table.
    """

    def __init__(self, input_dim: int, hidden_dims, output_dim: int, layer_norm: bool = False):
        """Choose the numbers of input, intermediate, and output columns.

        input_dim and output_dim are the input/output column counts.
        hidden_dims is one width or a list of intermediate widths; an empty
        list creates a single direct learned transformation. layer_norm
        optionally rescales each resulting row's internal values.
        """
        super().__init__()

        # Normalize a single hidden width to a list.
        if isinstance(hidden_dims, int):
            hidden_dims = [hidden_dims]
        elif not isinstance(hidden_dims, list):
            raise TypeError(f"hidden_dims must be int or list[int], got {type(hidden_dims).__name__}")

        # Validate: all positive integers
        for i, dim in enumerate(hidden_dims):
            if not isinstance(dim, int):
                raise ValueError(f"hidden_dims[{i}] must be int, got {type(dim).__name__}")
            if dim <= 0:
                raise ValueError(f"hidden_dims[{i}] must be positive, got {dim}")
        if layer_norm and output_dim < 2:
            raise ValueError("LayerNorm requires at least two output features")

        # Build layer sequence: [input_dim] + hidden_dims + [output_dim]
        # Insert SiLU after every affine layer except the final output
        layers = []
        dims = [input_dim] + hidden_dims + [output_dim]

        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))

            # SiLU after every affine map except the final output
            if i < len(dims) - 2:
                layers.append(nn.SiLU())

        if layer_norm:
            layers.append(nn.LayerNorm(output_dim))

        self.layers = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Transform input rows ``x`` into rows with output_dim columns.

        The row count is preserved; the learned transformations set the
        output values. This also participates in learning when training.
        """
        return self.layers(x)


class MessagePassingLayer(nn.Module):
    """Perform one round of information exchange along graph connections.

    First combine each connection with its two endpoint summaries. Then
    collect incoming connection information at each point and update
    the point's summary. Return both updated tables.
    One message-passing layer includes all three steps; the MLPs inside
    it have their own intermediate layers.
    """

    def __init__(
        self,
        latent_feature_dim: int,
        global_dim: int,
        mlp_hidden_dims=None,
        latent_layer_norm: bool = False,
    ):
        """Create the learned point and connection update functions.

        latent_feature_dim counts the learned features in each internal summary.
        global_dim is the count of inputs shared by the whole graph.
        mlp_hidden_dims and latent_layer_norm choose the internal functions.
        """
        super().__init__()

        # Resolve default
        if mlp_hidden_dims is None:
            mlp_hidden_dims = [latent_feature_dim]

        # Compute input dimensions for edge and node update MLPs
        edge_update_input_dim = 3 * latent_feature_dim + global_dim
        node_update_input_dim = 2 * latent_feature_dim + global_dim

        self.edge_mlp = MLP(
            edge_update_input_dim,
            mlp_hidden_dims,
            latent_feature_dim,
            layer_norm=latent_layer_norm,
        )
        self.node_mlp = MLP(
            node_update_input_dim,
            mlp_hidden_dims,
            latent_feature_dim,
            layer_norm=latent_layer_norm,
        )

    def update_edges(
        self,
        node_latent: Tensor,
        edge_latent: Tensor,
        edge_index: Tensor,
        global_row: Tensor,
    ) -> Tensor:
        """Return updated connection summaries using their endpoint information.

        node_latent and edge_latent are the current point/connection tables.
        edge_index gives a source and destination point for every connection;
        global_row supplies one row of inputs shared by all connections.
        """
        src = edge_index[0]
        dst = edge_index[1]
        global_edges = global_row.expand(edge_latent.shape[0], global_row.shape[1])
        edge_input = torch.cat(
            (
                edge_latent,
                node_latent.index_select(0, src),
                node_latent.index_select(0, dst),
                global_edges,
            ),
            dim=1,
        )
        return edge_latent + self.edge_mlp(edge_input)

    def aggregate_edges(self, node_latent: Tensor, edge_latent: Tensor, edge_index: Tensor) -> Tensor:
        """Collect incoming connection summaries for every destination point.

        Return one row per point by adding the summaries of connections
        arriving there. A point with no incoming connections receives zeros.
        """
        dst = edge_index[1]
        aggregated = torch.zeros(
            (node_latent.shape[0], edge_latent.shape[1]),
            dtype=node_latent.dtype,
            device=node_latent.device,
        )
        return aggregated.index_add(0, dst, edge_latent)

    def update_nodes(self, node_latent: Tensor, aggregated: Tensor, global_row: Tensor) -> Tensor:
        """Return updated point summaries using the collected incoming information.

        Combine each current point row, its aggregated connection row, and
        the inputs in global_row that are shared by the whole graph.
        """
        global_nodes = global_row.expand(node_latent.shape[0], global_row.shape[1])
        node_input = torch.cat((node_latent, aggregated, global_nodes), dim=1)
        return node_latent + self.node_mlp(node_input)

    def forward(
        self,
        node_latent: Tensor,
        edge_latent: Tensor,
        edge_index: Tensor,
        global_features: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Return point and connection tables after one exchange round.

        edge_index has a source row and a destination row. global_features
        is the one-dimensional list of inputs shared by the graph.
        """
        global_row = global_features.unsqueeze(0)
        edge_latent = self.update_edges(node_latent, edge_latent, edge_index, global_row)
        aggregated = self.aggregate_edges(node_latent, edge_latent, edge_index)
        node_latent = self.update_nodes(node_latent, aggregated, global_row)
        return node_latent, edge_latent


class MGNCore(nn.Module):
    """Turn point, connection, and graph-wide inputs into predictions per point.

    Encode creates internal summaries, process exchanges neighboring
    information, and decode turns the final point summaries into outputs.
    Training adjusts the learned functions used in all three steps.
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        global_dim: int,
        output_dim: int,
        latent_feature_dim: int,
        num_message_passing_layers: int = 2,
        *,  # Force keyword-only from here
        mlp_hidden_dims=None,
        latent_layer_norm: bool = False,
    ):
        """Choose input/output column counts and the size of internal summaries.

        node_dim, edge_dim, and global_dim count point, connection, and shared
        inputs. output_dim counts predictions per point. latent_feature_dim controls
        summary width; num_message_passing_layers controls the number of
        neighbor-information exchange rounds. mlp_hidden_dims selects the
        intermediate widths in all MLPs (one layer as wide as latent_feature_dim
        by default; an empty list selects direct transformations).
        latent_layer_norm rescales encoder and update-function outputs across
        their entries; it leaves the decoder's physical output unnormalized.
        """
        super().__init__()

        architecture = resolve_mgn_architecture(
            latent_feature_dim,
            num_message_passing_layers,
            mlp_hidden_dims=mlp_hidden_dims,
            latent_layer_norm=latent_layer_norm,
        )
        mlp_hidden_dims = architecture["mlp_hidden_dims"]

        # Register encoders, independent message-passing layers, then the decoder.
        self.node_encoder = MLP(
            node_dim,
            mlp_hidden_dims,
            latent_feature_dim,
            layer_norm=latent_layer_norm,
        )
        self.edge_encoder = MLP(
            edge_dim,
            mlp_hidden_dims,
            latent_feature_dim,
            layer_norm=latent_layer_norm,
        )

        # Each message-passing layer has its own learned weights.
        self.message_passing_layers = nn.ModuleList(
            [
                MessagePassingLayer(
                    latent_feature_dim,
                    global_dim,
                    mlp_hidden_dims,
                    latent_layer_norm=latent_layer_norm,
                )
                for _ in range(num_message_passing_layers)
            ]
        )

        self.node_decoder = MLP(latent_feature_dim, mlp_hidden_dims, output_dim)

    def encode(self, node_features: Tensor, edge_features: Tensor) -> Tuple[Tensor, Tensor]:
        """Convert input point and connection rows into internal summary rows.

        Return two tables with latent_feature_dim columns. Point and connection row
        counts remain unchanged; summary entries have no fixed physical units.
        """
        return self.node_encoder(node_features), self.edge_encoder(edge_features)

    def process(
        self,
        node_latent: Tensor,
        edge_latent: Tensor,
        edge_index: Tensor,
        global_features: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Exchange information between neighboring points for all configured rounds.

        Return the updated point and connection summary tables. edge_index
        identifies connections; global_features supplies graph-wide inputs.
        """
        edge_index = edge_index.to(torch.int64)
        for message_passing_layer in self.message_passing_layers:
            node_latent, edge_latent = message_passing_layer(node_latent, edge_latent, edge_index, global_features)
        return node_latent, edge_latent

    def decode(self, node_latent: Tensor) -> Tensor:
        """Convert each point's final summary into its predicted output values.

        Return one row per point and output_dim columns per row. The consuming
        model decides what these outputs mean and whether to rescale them.
        """
        return self.node_decoder(node_latent)

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
        global_features: Tensor,
    ) -> Tensor:
        """Return predictions for all points from a complete graph input.

        node_features is [N,node_dim], edge_index is [2,E] with source then
        destination indices, edge_features is [E,edge_dim], and global_features
        is [global_dim]. Return [N,output_dim], with one output row per point.
        """
        node_latent, edge_latent = self.encode(node_features, edge_features)
        node_latent, _ = self.process(node_latent, edge_latent, edge_index, global_features)
        return self.decode(node_latent)
