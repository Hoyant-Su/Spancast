# A level search's tree as rows of the shared value tree (text_chain.value_tree): a search that keeps `rows` prefixes a level
# (toks (levels, rows) their last tokens, pars (levels - 1, rows) their parents in the level before, vals (levels, rows)
# their log-probabilities) laid out one row a leaf, used by every drafter whose tree is a level search (the hidden Markov
# drafter's beam, the causal head's exact level search)
import torch


@torch.no_grad()
def leaf_paths(toks, pars, vals):
 # the beam's tree (beam: toks, pars, vals) as rows of the shared value tree (text_chain.value_tree): one row a leaf
 # (a kept prefix none of whose extensions was kept) with its whole path ((S + 1) rows, S + 1 drafter tokens), every
 # slot's reach probability (0 after the leaf; every slot 0 in the rows of the other nodes) and its first own slot.
 # Every node continues the row of its most probable child (ties by index): a row owns its path from its last node
 # that is not its parent's most probable child (0 if none), so the most probable path is one row from the first
 # slot and every other row starts where it leaves a more probable one, as the transformer drafter's path and rows
 # do. The value tree lays the rows out in order of their first own node's value until the 127 target tokens are
 # spent; rows owning from their common prefix with an earlier leaf (by index, shallower first) put the short leaves
 # first and cut the most probable deep paths: the kept texts reach 9.9 target tokens, the laid-out
 # tree 5.8; every transformer-drafter tree keeps them all)
    S1, R = toks.shape; dev = toks.device; lv = torch.arange(S1, device=dev); ar = torch.arange(R, device=dev); ninf = float('-inf')
    a = ar.expand(S1, S1, R).clone()                                                               # a[t, u]: the level-u ancestor of node (t, r), u <= t
    for u in range(S1 - 1, 0, -1): a[:, u - 1] = torch.where((lv >= u)[:, None], pars[u - 1][a[:, u]], a[:, u - 1])
    leaf = torch.cat([torch.ones(S1 - 1, R, dtype=torch.bool, device=dev).scatter(1, pars, False), torch.ones(1, R, dtype=torch.bool, device=dev)])
    up = (pars + lv[:-1, None] * R).flatten(); v = vals[1:].flatten()                             # every node's parent (flat over levels) and value
    top = torch.full((S1 * R,), ninf, device=dev).scatter_reduce(0, up, v, 'amax')[up]
    pick = torch.full((S1 * R,), R, device=dev).scatter_reduce(0, up, torch.where(v == top, ar.repeat(S1 - 1), R), 'amin')[up]
    heavy = torch.cat([ar == vals[0].argmax(), ar.repeat(S1 - 1) == pick]).view(S1, R)            # a node is its parent's most probable child
    own = (lv[None, :, None] <= lv[:, None, None]) & ~heavy[lv[None, :, None], a]                  # (t, u, r): the path's node at level u starts a row
    first = torch.where(own, lv[None, :, None], 0).amax(1)
    paths = toks[lv[None, :, None], a]; val = torch.where((lv[None, :] <= lv[:, None])[..., None] & leaf[:, None, :], vals[lv[None, :, None], a].exp(), 0.)
    return paths.permute(0, 2, 1).reshape(S1 * R, S1), val.permute(0, 2, 1).reshape(S1 * R, S1), first.flatten()
