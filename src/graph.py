"""Mô hình hoá dữ liệu thành đồ thị hai phía người dùng – phim.

- Nút: người dùng (bipartite=0, thuộc tính tuổi, giới tính, nghề nghiệp) và phim
  (bipartite=1, thuộc tính tên phim, thể loại).
- Cạnh: một lượt đánh giá, vô hướng, trọng số là rating 1..5, kèm timestamp.
"""

import networkx as nx


def user_node(user_id):
    return f"u{user_id}"


def item_node(item_id):
    return f"i{item_id}"


def build_bipartite_graph(ratings, users, items):
    graph = nx.Graph()
    for row in users.itertuples(index=False):
        graph.add_node(user_node(row.user_id), bipartite=0, age=row.age,
                       gender=row.gender, occupation=row.occupation)
    for row in items.itertuples(index=False):
        graph.add_node(item_node(row.item_id), bipartite=1, title=row.title, genres=row.genres)
    for row in ratings.itertuples(index=False):
        graph.add_edge(user_node(row.user_id), item_node(row.item_id),
                       weight=row.rating, timestamp=row.timestamp)
    return graph


def node_sets(graph):
    users = [n for n, d in graph.nodes(data=True) if d["bipartite"] == 0]
    items = [n for n, d in graph.nodes(data=True) if d["bipartite"] == 1]
    return users, items
