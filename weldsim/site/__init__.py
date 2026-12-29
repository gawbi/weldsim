"""절차적 현장 생성기: 가상 일관제철소의 구조물과 용접선을 seed·progress 로 만든다.

치수는 모두 연출용 가정값이다. 실제 제철소의 배치도·설비 치수를 쓰지 않는다 (CLAUDE.md 규칙 5).

    from weldsim.site import build_site
    site = build_site(seed=0)                 # 전체 단지 (부재마다 세워지는 시점 t_on 이 붙어 있다)
    site.at(0.4)                              # 진척 40 % 까지 세워진 부재와 지금 용접할 이음
"""
from .builder import Site, SiteSeam, Structure
from .plant import ZONES, build_site, random_cell

__all__ = ["Site", "SiteSeam", "Structure", "ZONES", "build_site", "random_cell"]
