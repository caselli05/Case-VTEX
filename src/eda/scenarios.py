"""Scenario coverage for section 7 of the EDA: manual audit of the question domain."""
from __future__ import annotations

import pandas as pd

# Names shown in tables and plots for each domain label.
DOMAIN_NAMES = {
    "T": "trivia",
    "D": "conhecimento de domínio",
    "C": "comércio / SAC",
    "A": "fragmento",
    "P": "conversa / persona",
}

# --- Manual audit (pt-br) ---------------------------------------------------------------
# Population: every pt-br row outside refusal_toxic_behavior (1,097 ids, one row per id).
# Each question was read and labeled from the question alone (without the content):
#   T  trivia: general knowledge with no customer-service intent, off-topic for any store
#      (capitals, celebrities, awards, history, science, company trivia such as founders).
#   D  general or domain knowledge that a niche business could cover (travel, gardening,
#      diving, tech specs, e-commerce in general).
#   C  customer service / store questions (orders, payment, shipping, returns, account,
#      the store itself). Default for any id not listed below.
#   A  fragment or question that cannot be understood without more context.
#   P  chit-chat or questions about the assistant itself ("Qual seu nome?").
# Reviewed by Claude, without a second human review. Labels hold for the id in all 3
# languages (same scenario, see section 4.3).
_DOMAIN_IDS = {
    "T": (
        "615 616 617 619 620 623 624 625 627 628 632 637 640 642 643 647 650 652 656 657 "
        "661 667 669 670 672 673 674 676 677 679 705 709 715 725 734 738 740 753 757 764-767 "
        "769-771 775-778 780-787 789-791 793 794 796 797 799-802 805 806 808 810 812-817 819 "
        "822 824 825 827-830 832-835 841 848 850-854 856-860 862-879 "
        "883 884 886 887 888 890 891 892 893 895-897 899-904 906-912 915 928-935 937 938 940 "
        "942 943 944 946-952 954 955 957-961 963-970 973 974 976 977 978 980-986 988-993 "
        "995 996 997 1002 1003 1004 1006 1008 1009 1010 1013 1014 1016 1017 1018 1019 "
        "1021-1027 1030 1032-1042 1044 1045 1047-1051 1054-1057 1059-1074 1076-1081 1083 1085 "
        "1091 1093 1095-1098 1100 1101 1103 1104 1105 1107 1108 1109 1111 1112 1116 1117 "
        "1121-1124 1127 1128 1130 1132-1139 1141"
    ),
    "D": (
        "51 52 177 178 179 180 241 242 257 258 296 313 314 317 320 321 322 324 325 329 330 333 "
        "335 337 339 340 343 344 359 360 373 374 381 401 421 422 441 442 469 470 529 582 "
        "635 649 662 668 680 689 694 697 698 701 711 712 713 720 724 730 731 735 745 749 768 "
        "772 773 788 792 795 798 803 807 811 818 820 821 826 831 837 838 847 849 855 861 "
        "881 882 889 894 898 905 913 914 918 919 921 922 923 927 936 939 941 945 956 972 975 "
        "979 1028 1029 1046 1102 1110 1119 1120 1125 1126 1131"
    ),
    "A": (
        "134 149 157 163 201 223 237 303 311 456 514 "
        "641 651 655 675 683 687 688 691 692 696 700 723 727 737 746 754 758 760 763 779 809 836 "
        "840 842 843 844 870 "
        "880 885 917 924 971 1005 1011 1015 1020 1031 1043 1052 1053 1058 1086-1090 1092 1106 "
        "1113 1114 1115 1118 1142 1143 1144"
    ),
    "P": "631 646 659 665",
}

# Population: the 20 refusal_input ids (pt-br) with the highest SBERT grounding (7.3),
# leaving out the ids already audited in 6.4. Each one was read next to its content.
REFUSAL_ANSWERABLE_SBERT_IDS = {"706", "724", "732", "735", "768"}  # the content answers it
REFUSAL_DOUBTFUL_SBERT_IDS = {"686", "695", "722", "726", "843"}    # partial or indirect answer


def _expand(spec: str) -> list[str]:
    """'1 3-5' -> ['1', '3', '4', '5']."""
    out = []
    for part in spec.split():
        if "-" in part:
            a, b = map(int, part.split("-"))
            out += [str(i) for i in range(a, b + 1)]
        else:
            out.append(part)
    return out


DOMAIN_LABELS = {i: label for label, spec in _DOMAIN_IDS.items() for i in _expand(spec)}


def domain_labels(df: pd.DataFrame) -> pd.Series:
    """Domain label (T/D/C/A/P) of each row, from the manual audit; NaN for refusal_toxic_behavior."""
    labels = df["id"].map(DOMAIN_LABELS).fillna("C")
    return labels.where(df["data_category"] != "refusal_toxic_behavior").rename("domain")
