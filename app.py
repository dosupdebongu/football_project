import streamlit as st
import pandas as pd
import json
from dotenv import load_dotenv

load_dotenv()

from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool

# =====================================================
# Streamlit 설정
# =====================================================

st.set_page_config(
    page_title="⚽ AI Football Coach",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ AI Football Coach")
st.caption("CrewAI 기반 축구 전술 분석 플랫폼")

# =====================================================
# 입력
# =====================================================

col1, col2 = st.columns(2)

with col1:
    my_team = st.text_input(
        "우리 팀",
        value="대한민국"
    )

with col2:
    opponent_team = st.text_input(
        "상대 팀",
        value="남아프리카 공화국"
    )

analyze_btn = st.button(
    "⚽ 경기 분석 시작",
    use_container_width=True
)

# =====================================================
# CrewAI
# =====================================================

def football_analysis(my_team, opponent_team):

    search_tool = SerperDevTool()

    manager_agent = Agent(
        role="축구 감독",
        goal="최적의 전술과 지금 현재 선발 명단을 수립",
        backstory="""
        UEFA Pro License 보유 감독.
        여러 분석 결과를 종합하여 최종 전략을 수립한다.
        """,
        allow_delegation=True,
        llm="gpt-5.4-mini"
    )

    my_team_agent = Agent(
        role="우리팀 분석가",
        goal=f"{my_team} 선수단 분석",
        backstory="축구 전력 분석관",
        tools=[search_tool],
        verbose=True,
        llm="gpt-5.4-mini"
    )

    opponent_agent = Agent(
        role="상대팀 스카우터",
        goal=f"{opponent_team} 선수단 분석",
        backstory="국제 경기 전문 스카우터",
        tools=[search_tool],
        verbose=True,
        llm="gpt-5.4-mini"
    )

    tactic_agent = Agent(
        role="전술 분석가",
        goal="상대팀에 맞는 최적 포메이션 추천",
        backstory="현대 축구 전술 전문가",
        tools=[search_tool],
        verbose=True,
        llm="gpt-5.4-mini"
    )

    task = Task(
        description=f"""
        {my_team} 와 {opponent_team} 의 경기 분석.

        반드시 아래 JSON 형식으로만 출력하시오.

        {{
            "my_team": {{
                "GK": [],
                "DF": [],
                "MF": [],
                "FW": []
            }},
            "opponent_team": {{
                "GK": [],
                "DF": [],
                "MF": [],
                "FW": []
            }},
            "team_comparison": {{
                "attack": "",
                "midfield": "",
                "defense": ""
            }},
            "formation": "",
            "best11": {{
                "GK":"",
                "LB":"",
                "CB1":"",
                "CB2":"",
                "RB":"",
                "CM1":"",
                "CM2":"",
                "CAM":"",
                "LW":"",
                "ST":"",
                "RW":""
            }},
            "strategy":"",
            "prediction":""
        }}

        JSON 외 텍스트 금지.
        """,
        expected_output="JSON",
        agent=manager_agent
    )

    crew = Crew(
        agents=[
            my_team_agent,
            opponent_agent,
            tactic_agent
        ],
        tasks=[task],
        process=Process.hierarchical,
        manager_agent=manager_agent,
        verbose=True
    )

    result = crew.kickoff()

    return result


# =====================================================
# 실행
# =====================================================

if analyze_btn:

    with st.spinner("AI 감독이 전술 회의 중입니다..."):

        try:

            result = football_analysis(
                my_team,
                opponent_team
            )

            if hasattr(result, "raw"):
                result = result.raw

            data = json.loads(str(result))

            # ====================================
            # 탭
            # ====================================

            tab1, tab2, tab3, tab4 = st.tabs(
                [
                    "🏠 우리팀",
                    "🕵️ 상대팀",
                    "📋 전술",
                    "⚽ 베스트11"
                ]
            )

            # ====================================
            # 우리팀
            # ====================================

            with tab1:

                st.subheader(f"{my_team} 스쿼드")

                rows = []

                for pos, players in data["my_team"].items():
                    for p in players:
                        rows.append(
                            {
                                "포지션": pos,
                                "선수": p
                            }
                        )

                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True
                )

            # ====================================
            # 상대팀
            # ====================================

            with tab2:

                st.subheader(f"{opponent_team} 스쿼드")

                rows = []

                for pos, players in data["opponent_team"].items():
                    for p in players:
                        rows.append(
                            {
                                "포지션": pos,
                                "선수": p
                            }
                        )

                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True
                )

            # ====================================
            # 전술
            # ====================================

            with tab3:

                st.subheader("전력 비교")

                st.markdown(
                    f"""
                    **공격력**

                    {data['team_comparison']['attack']}

                    **중원**

                    {data['team_comparison']['midfield']}

                    **수비력**

                    {data['team_comparison']['defense']}
                    """
                )

                st.subheader("추천 포메이션")

                st.success(
                    data["formation"]
                )

                st.subheader("승리 전략")

                st.info(
                    data["strategy"]
                )

                st.subheader("예상 결과")

                st.warning(
                    data["prediction"]
                )

            # ====================================
            # 베스트11
            # ====================================

            with tab4:

                st.subheader("예상 베스트11")

                best11 = data["best11"]

                formation_text = f"""
        LW : {best11['LW']}      ST : {best11['ST']}      RW : {best11['RW']}

                                CAM : {best11['CAM']}

                      CM : {best11['CM1']}      CM : {best11['CM2']}

LB : {best11['LB']} CB : {best11['CB1']}    CB : {best11['CB2']}    RB : {best11['RB']}

                 GK : {best11['GK']}
"""

                st.code(
                    formation_text,
                    language="text"
                )

        except Exception as e:

            st.error(
                f"오류 발생 : {e}"
            )