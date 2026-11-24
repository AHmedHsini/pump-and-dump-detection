"""Petites fonctions qui ÉCRIVENT l'interprétation d'un résultat en français.

Ainsi, quand on relance le notebook avec d'autres données, la phrase d'interprétation
suit automatiquement les nouveaux chiffres (pas de commentaire « figé » qui deviendrait faux).
"""
from __future__ import annotations

from IPython.display import Markdown, display


def say(text: str) -> None:
    display(Markdown(text))


def test(name: str, p: float, h0: str, if_reject: str, if_keep: str, alpha: float = 0.05) -> None:
    """Décision d'un test : on rejette H0 si p < alpha."""
    if p != p:  # NaN
        say(f"**{name}** : p-valeur non calculable.")
        return
    if p < alpha:
        say(f"🧭 **{name}** : p = {p:.3g} < {alpha} ⇒ on **rejette** H0 (« {h0} »). {if_reject}")
    else:
        say(f"🧭 **{name}** : p = {p:.3g} ≥ {alpha} ⇒ on **ne rejette pas** H0 (« {h0} »). {if_keep}")


def compare(a_name: str, a: float, b_name: str, b: float, what: str, higher_is_better: bool = True, fmt="{:.3f}") -> None:
    better = a > b if higher_is_better else a < b
    ratio = (a / b) if b else float("nan")
    say(f"🧭 {what} : {a_name} = {fmt.format(a)} contre {b_name} = {fmt.format(b)} "
        f"({'meilleur' if better else 'moins bon'} ; rapport ≈ {ratio:.1f}).")
