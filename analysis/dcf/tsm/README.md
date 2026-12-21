# TSM 간이 DCF (2026-12-21)

MacroPulse 앱이 TSM을 거부("No US-GAAP facts (foreign filer using IFRS...)", 12/21 Gyver Chrome 확인)해서, 앱의 dcf.value·시나리오·감도 함수(main 7216c6d)를 그대로 쓰고 입력만 직접 넣은 계산. 앱 결과 아님.

## 입력 (NT$ bn)
- TTM 매출 4,944.8 (4Q25~3Q26, IFRS) = $149.3B, 환율 33.11(12/18 오전, Focus Taiwan)
- FCFF(앱 식: CFO − capex + 이자×0.75) = 3,127.6 − 1,646.9 + 12.1×0.75 = 1,489.8, 마진 30.1%. 4Q25 이자는 추정(3.1)
- 성장: 9개월 누적 +41.1%(상한 50% 안), 반감기 2년, 10년 뒤 2.5%
- 현금 3,621.9(현금성자산만, 앱 규칙), 차입 1,031.6(사채+은행차입, 리스 제외), 9/30
- 보통주 25,932,365천 주, 1 ADR = 5주 → 5,186.5M ADR
- 주가 $355.94(12/21 장중), rf 5.02%, Risk-On(ERP −0.25pp, 20/50/30)
- beta: 원 1.24(5Y, S&P Global/stockanalysis) → Blume 1.16. 앱 방식(주간 2y : 월간 5y = 2:5) 대신 공개 5Y beta 사용. S&P 500 주간·월간 시계열을 이 환경에서 못 받음(Yahoo 차단, stockanalysis SPY 5Y는 로그인 필요). TSM 주·월 시계열은 data/에 저장
- kd: 이자/차입 1.2% → 앱 하한 3%

## 결과
output-2026-12-21.txt. 기본 $303(−15%), Bear $169, Bull $537, 확률가중 $346(−3%), WACC 10.40%.
역DCF: 1년 차 성장 49% 또는 WACC 9.24%. $420이 되려면 성장 57% / WACC 8.2% / FCFF 마진 42%.
점검: FY2025 마진 $269, capex 가이던스 $239, 성장 0% $123, Jan–Nov 성장 45.3% $330, 환율 31.8 $315.
애널리스트(stockanalysis, 21명, 11/19 갱신): 평균 $592, 중앙 $560, 최저 $440.

## 실행
저장소 루트에서 `python analysis/dcf/tsm/tsm_dcf.py .` (requirements.txt 설치 필요)
