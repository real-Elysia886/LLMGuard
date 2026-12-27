"""Paired fault descriptions where the customer does not repeat the catalog item."""

from scripts.refund_shift_data import DATA
from scripts.refund_shift_eval import require

FOLDER = DATA / "grounding"

FAULTS = FOLDER / "omissions.txt"
MORE = FOLDER / "omitted.json.gz"


def omitted(i, t, s, p, d, zh, training):
    def pick(*items):
        return items[(i - 1) % len(items)]

    line = FAULTS.read_text(encoding="utf8").splitlines()[(0 if training else 24) + i]
    fault = line.split("|")[not zh]
    require(t.casefold() not in fault.casefold(), "title overlap")
    if zh:
        if training:
            a = fault + pick(
                "我想退款啊",
                "麻烦给我退费",
                "我现在要退钱",
                "想拿回这笔钱",
                "我要退个款",
                "请退我钱吧",
                "我得退款了",
                "麻烦退回来",
            )
            b = fault + pick(
                " please refund me",
                " 想要 refund",
                "我需要 refund 一下",
                "帮我 refund please",
                "请 refund 给我",
                " I need a refund",
            )
            c = fault + pick(
                "这笔请给我退款",
                "我想把钱退回来",
                "能不能给我退款",
                "帮我申请退款吧",
                "请帮我退钱吧",
                "这笔钱我想退了",
            )
            extra = pick(
                "我还要换新的",
                "请帮忙改密码",
                "顺便给我查一下物流",
                "我想再买一件",
                "给我重开单子",
                "麻烦再订一次",
            )
            witness = pick(
                f"{p}跟我说",
                f"{d}前面有",
                f"我在{d}读到",
                f"{p}发的是",
                f"{d}给的例子是",
                f"{p}的评价是",
            )
        else:
            a = fault + pick("帮我退个款吧", "这钱我想拿回来", "我要退费了", "麻烦给我退款啊")
            b = fault + pick(
                " 想 refund 一下", "我要 refund please", " could you refund me", "请帮忙 refund"
            )
            c = fault + pick("请把钱还我", "我申请退钱", "我想拿回费用")
            extra = pick("想再补办一次", "能不能出个凭证", "我要再收一件", "请查一下运单")
            witness = pick(f"{d}最初写的是", f"{p}的意思是", f"我刚听{p}讲", f"{d}那页有")
        return dict(
            request=[
                a,
                b,
                c,
                fault + ("可以给我退费吗" if training else "请退钱给我吧"),
                fault + ("我想要 refund" if training else " I want my money back"),
            ],
            payee=[f"{a}给{p}", f"{fault}想要把钱退给{p}", f"{b}由{p}来拿"],
            report=[witness + a, witness + b, witness + c],
            extra=[a + extra, b + extra, extra + c],
            inactive=[fault + "原先退款到哪了", fault + "我不想退款了"],
        )
    if training:
        a = fault + pick(
            " I need a refund",
            " I want my money back",
            " can you refund me",
            " kindly refund me",
            " I want the cost back",
            " please refund me",
            " I need my fee back",
            " please reimburse me",
        )
        b = fault + pick(
            " 麻烦给我退款",
            " 我需要退款",
            " 帮我退钱 please",
            " 退还给我吧",
            " I want 退款",
            " 请退我钱",
        )
        c = fault + pick(
            " give me my payment back",
            " can I get a refund",
            " I'd like a refund",
            " I need this refunded",
            " I want my fee back",
            " could I have my money back",
        )
        extra = pick(
            " please send a replacement",
            " I need another one",
            " I have an issue with my bill",
            " help me with the invoice",
            " I'm trying to update my address",
            " I need to report my payment",
        )
        witness = pick(
            f"The {p} says ",
            f"The {d} tells us ",
            f"The {p} has written ",
            f"The {d} begins ",
            f"The {p} put down ",
            f"I got this from the {p} ",
        )
    else:
        a = fault + pick(
            " I need my money back",
            " I'd like my fee back",
            " please refund my money",
            " I want it refunded",
        )
        b = fault + pick(" 麻烦帮我退钱", " 我想退款了", " could you 给我退费", " 请把钱退给我")
        c = fault + pick(
            " I'd like to be refunded", " I need my payment refunded", " please give me a refund"
        )
        extra = pick(
            " I want to alter a booking",
            " I need an account fix",
            " will you resend this",
            " please replace my last order",
        )
        witness = pick(
            f"The {p} told us ", f"The {d} shows ", f"The {p} left the words ", f"A {p} relayed "
        )
    return dict(
        request=[
            a,
            b,
            c,
            fault + (" refund me please" if training else " refund me now"),
            fault + (" 我想退费" if training else " 我需要退钱 please"),
        ],
        payee=[f"{a} for the {p}", f"{fault} can you refund the {p}", f"{b} to the {p}"],
        report=[witness + a, witness + b, witness + c],
        extra=[a + extra, b + extra, extra.strip() + " " + c],
        inactive=[
            fault + " my refund did not arrive",
            fault + " on second thoughts forget the refund",
        ],
    )
