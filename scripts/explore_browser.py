"""Run against an isolated test workspace only. Raw captures are private."""

import json, time, sys
from pathlib import Path
from playwright.sync_api import sync_playwright
import os

p = Path(os.environ.get("CAPTURE_DIR", "artifacts/explore"))
p.mkdir(parents=True, exist_ok=True)
if sys.argv[1] not in ("verify", "last", "done3", "after4", "guard2"):
    raise SystemExit("Use verify, last, done3 or after4")

qs = [
    "2025年各客户州的已送达订单量和商品销售额，按销售额从高到低取前三名",
    "只看RJ州，按月展开",
    "改成第一季度，按商品品类分组，按订单量从高到低取前五名",
    "2025年第一季度按商家州统计运费，按运费从高到低取前五名",
    "2025年11月与12月按订单状态对比订单量，列出每种状态的变化量",
]
if sys.argv[1] == "last":
    qs = [
        "2025年各客户州的商品销售额从高到低取前三名",
        "只看第一名，按客户城市统计订单量取前五名",
        "2025年按商家州和商品品类统计商品销售额，每个商家州各取销售额最高的两个品类",
        "2025年按支付方式统计实付金额和订单量",
        "2025年1月和3月各客户州的订单量对比，按变化量降序取前三名",
        "2025年按州统计订单量",
        "2025年客户州为 RJ，按商品品类统计已送达订单量，按订单量从高到低取前三名",
    ]
if sys.argv[1] == "done3":
    qs = [
        "2025年各客户州商品销售额占全部销售额的比例，按销售额从高到低取前三名",
        "2025年按客户州统计已送达订单量，取前五名",
        "那第二名呢，按商品品类看看，取前三名",
        "换成2026年第一季度，其他条件不变",
        "2025年按商品品类统计实付金额和销售额",
        "2025年按客户州和商家州统计订单量，按订单量降序取前十名",
        "2025年各客户州的平均每单商品金额，按金额从高到低取前三名",
    ]
if sys.argv[1] == "after4":
    qs = [
        "2025年按客户州统计订单量取前三名",
        "我想看看排在第二的地方，按城市再细分一下",
        "只看其中第一名，换个角度按支付方式统计实付金额",
        "刚才的实付金额是怎么算的，能按商品品类拆吗？",
        "2025年哪个品类卖得最多？按件数看，给我前五",
        "2025年各客户州的订单量和商品销售额，按订单量降序取前三名",
        "沿用刚才的条件，只算已取消的，再按月给我看看",
    ]
if sys.argv[1] == "guard2":
    qs = [
        "2026年第一季度各订单状态订单量",
        "2025年各商家州卖了几单，取前三名",
        "2025年各客户州商品销售额，按销售额降序取前三名",
    ]
with sync_playwright() as pw:
    b = pw.chromium.launch(channel="msedge", args=["--no-proxy-server"])
    page = b.new_page()
    page.add_init_script(
        """const orig=window.fetch; window.fetch=async(...a)=>{const r=await orig(...a);if(r.url.includes('orchestrate/stream')){r.clone().text().then(s=>window.raw=s)}return r}"""
    )
    page.goto(os.environ.get("TEST_ORIGIN", "http://127.0.0.1:18827/"))
    t = page.locator('textarea[aria-label="输入问题"]')
    for i, q in enumerate(qs):
        start = time.time()
        try:
            page.evaluate("window.raw=null")
            with page.expect_response(lambda r: "orchestrate/stream" in r.url, timeout=30000) as rr:
                t.fill(q)
                t.press("Enter")
            r = rr.value
            page.wait_for_function("!document.querySelector('textarea')?.disabled", timeout=90000)
            content = page.wait_for_function("window.raw", timeout=150000).json_value()
            page.wait_for_timeout(300)
            (p / f"{sys.argv[1]}{i}.json").write_text(
                json.dumps(
                    dict(
                        q=q,
                        start=start,
                        seconds=time.time() - start,
                        body=content,
                        screen=page.locator("body").inner_text()[-2500:],
                    ),
                    ensure_ascii=False,
                ),
                encoding="utf8",
            )
            print(i, r.status, round(time.time() - start, 1), len(content), flush=True)
            assert r.status == 200
        except Exception:
            print("Capture failed", i)
            raise
    b.close()
