# NCAA D-I CBB Quant Pipeline — Audit Part 2 (Metrics & Graded Logs)
Generated: Dec 6, 2026 11:20 AM CST

## 1. Model Metadata & 5-Fold Walk-Forward CV (`models/model_meta.pkl`)
```json
{
  "model_version": "3.3-hardened",
  "n_train_games": 11175,
  "latest_game_date": "2026-12-05",
  "trained_at_ct": "Dec 6, 2026 11:20 AM CST",
  "margin_feature_cols": [
    "kenpom_margin",
    "maturity_x_kenpom",
    "anch_ortg_diff",
    "anch_drtg_diff",
    "efg_diff",
    "opp_efg_diff",
    "tov_diff",
    "oreb_diff",
    "ftr_diff",
    "is_home_court",
    "rest_diff",
    "b2b_diff"
  ],
  "total_feature_cols": [
    "tot_kenpom_sum",
    "tot_exp_pace",
    "home_tot_ortg",
    "home_tot_drtg",
    "away_tot_ortg",
    "away_tot_drtg",
    "tot_efg_mean",
    "tot_opp_efg_mean",
    "tot_fg3a_rate_mean",
    "tot_fta_rate_mean",
    "tot_tov_rate_mean",
    "tot_oreb_pct_mean",
    "home_is_b2b",
    "away_is_b2b",
    "is_home_court",
    "sample_maturity"
  ],
  "margin_ridge_weight": 0.85,
  "total_ridge_weight": 0.55,
  "spread_sigma": 11.7613,
  "total_sigma": 17.0791,
  "cv_metrics": {
    "n_oos_games": 5798,
    "val_start_date": "2025-11-23",
    "val_end_date": "2026-12-05",
    "spread_mae": 9.27,
    "spread_rmse": 11.76,
    "ridge_only_spread_mae": 9.27,
    "total_mae": 13.47,
    "total_rmse": 17.08,
    "ridge_only_total_mae": 13.51,
    "winner_acc": 0.7061,
    "log_loss": 0.5477,
    "brier_score": 0.1871
  },
  "cv_folds": [
    {
      "fold": 1,
      "start_date": "2025-11-23",
      "end_date": "2025-12-23",
      "n_train": 5377,
      "n_val": 1163,
      "ridge_spread_mae": 9.78,
      "ridge_total_mae": 13.48,
      "blend55_total_mae": 13.45
    },
    {
      "fold": 2,
      "start_date": "2025-12-27",
      "end_date": "2026-01-25",
      "n_train": 6540,
      "n_val": 1387,
      "ridge_spread_mae": 8.93,
      "ridge_total_mae": 13.79,
      "blend55_total_mae": 13.76
    },
    {
      "fold": 3,
      "start_date": "2026-01-26",
      "end_date": "2026-02-24",
      "n_train": 7927,
      "n_val": 1398,
      "ridge_spread_mae": 8.84,
      "ridge_total_mae": 13.68,
      "blend55_total_mae": 13.63
    },
    {
      "fold": 4,
      "start_date": "2026-02-25",
      "end_date": "2026-03-28",
      "n_train": 9325,
      "n_val": 884,
      "ridge_spread_mae": 8.95,
      "ridge_total_mae": 12.96,
      "blend55_total_mae": 12.9
    },
    {
      "fold": 5,
      "start_date": "2026-03-29",
      "end_date": "2026-12-05",
      "n_train": 10209,
      "n_val": 966,
      "ridge_spread_mae": 10.07,
      "ridge_total_mae": 13.4,
      "blend55_total_mae": 13.37
    }
  ],
  "ridge_alphas": {
    "margin": 1.0,
    "total": 5.0802180469130205
  }
}
```

## 2. Forward Projections & Graded Results (`data/historical_projections.csv`)
Total logged rows: 147 (showing latest 120)
```csv
game_date,game_state,away_team_name,home_team_name,proj_home_margin,proj_total_pts,book_spread,book_total,odds_provider,spread_pick_side,spread_pick_line,spread_pick_juice,spread_edge_pts,is_sweet_spot,total_pick_side,total_pick_line,total_edge_pts,ml_pick_side,ml_pick_odds,ml_edge_pct,ml_model_prob,actual_away_pts,actual_home_pts,spread_result,spread_units,total_result,total_units,ml_result,ml_units,graded
2026-12-05,post,Illinois St,Chicago St,-15.0,140.59,15.5,139.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,54.0,63.0,,,,,,,True
2026-12-05,post,Long Island,G Washington,20.12,153.12,-20.5,149.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,57.0,88.0,,,,,,,True
2026-12-05,post,Mercyhurst,Morgan St,-3.05,138.35,2.5,139.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,71.0,69.0,,,,,,,True
2026-12-05,post,Norfolk St,Campbell,15.6,145.12,-11.5,143.5,DraftKings,HOME,-11.5,-106.0,4.1,True,PASS,,0.0,PASS,,0.0,,72.0,84.0,WIN,0.9434,,,,,True
2026-12-05,post,Cornell,Colgate,5.55,150.28,-4.5,156.5,DraftKings,PASS,,,0.0,False,UNDER,156.5,6.22,PASS,,0.0,,74.0,82.0,,,WIN,0.8929,,,True
2026-12-05,post,Incarnate Word,SE Louisiana,4.07,144.41,-6.5,139.5,DraftKings,PASS,,,0.0,False,OVER,139.5,4.91,PASS,,0.0,,63.0,68.0,,,LOSS,-1.0,,,True
2026-12-05,post,St Thomas,Bucknell,-10.86,149.48,9.5,145.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,69.0,79.0,,,,,,,True
2026-12-05,post,Yale,Delaware,2.37,132.81,2.5,136.5,DraftKings,HOME,2.5,-107.0,4.87,True,PASS,,0.0,HOME,120.0,12.57,58.0,58.0,76.0,WIN,0.9346,,,WIN,1.2,True
2026-12-05,post,Presbyterian,Morehead St,-3.71,147.01,4.5,145.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,60.0,69.0,,,,,,,True
2026-12-05,post,UMBC,Delaware St,2.97,146.47,3.5,144.5,DraftKings,HOME,3.5,-112.0,6.47,True,PASS,,0.0,HOME,142.0,18.7,60.0,64.0,60.0,LOSS,-1.0,,,LOSS,-1.0,True
2026-12-05,post,E Illinois,Bellarmine,11.69,131.55,-9.5,132.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,71.0,79.0,,,,,,,True
2026-12-05,post,NC A&T,MD Eastern,-5.38,134.26,5.5,132.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,72.0,41.0,,,,,,,True
2026-12-05,post,Hofstra,LSU,21.16,141.91,-24.5,141.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,63.0,86.0,,,,,,,True
2026-12-05,post,SC Upstate,NC Central,5.37,139.46,-2.5,141.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,HOME,-135.0,10.24,67.7,56.0,53.0,,,,,LOSS,-1.0,True
2026-12-05,post,Monmouth,Lehigh,1.14,146.63,-1.5,142.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,71.0,74.0,,,,,,,True
2026-12-05,post,Western KY,Evansville,-7.82,154.93,9.5,151.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,65.0,79.0,,,,,,,True
2026-12-05,post,Omaha,Lindenwood,1.67,144.75,-1.5,145.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,84.0,71.0,,,,,,,True
2026-12-05,post,La Salle,Drexel,6.25,145.75,1.5,142.5,DraftKings,HOME,1.5,-121.0,7.75,True,PASS,,0.0,HOME,-102.0,19.85,70.3,74.0,64.0,LOSS,-1.0,,,LOSS,-1.0,True
2026-12-05,post,New Mexico St,New Mexico,17.45,151.08,-20.5,150.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,64.0,72.0,,,,,,,True
2026-12-05,post,Drake,Michigan St,19.84,143.27,-23.5,143.5,DraftKings,AWAY,23.5,-107.0,3.66,False,PASS,,0.0,PASS,,0.0,,67.0,77.0,WIN,0.9346,,,,,True
2026-12-05,post,Southern,Fresno St,13.81,155.82,-12.5,153.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,69.0,87.0,,,,,,,True
2026-12-05,post,Tarleton St,Pitt,22.73,151.06,-21.5,147.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,50.0,70.0,,,,,,,True
2026-12-05,post,Ohio,C Michigan,3.64,155.91,3.5,159.5,Draft Kings,HOME,3.5,-117.0,7.14,True,PASS,,0.0,HOME,136.0,19.84,62.2,91.0,77.0,LOSS,-1.0,,,LOSS,-1.0,True
2026-12-05,post,Milwaukee,N Illinois,6.16,144.96,-4.5,142.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,66.0,84.0,,,,,,,True
2026-12-05,post,FIU,Jacksonville,-3.24,161.58,4.5,158.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,79.0,77.0,,,,,,,True
2026-12-05,post,Washington,Utah,-3.01,139.39,-1.5,140.5,Draft Kings,AWAY,1.5,-107.0,4.51,True,PASS,,0.0,AWAY,110.0,12.53,60.2,67.0,76.0,LOSS,-1.0,,,LOSS,-1.0,True
2026-12-05,post,Winthrop,Coastal,2.85,159.55,-3.5,158.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,80.0,88.0,,,,,,,True
2026-12-05,post,UTSA,South Alabama,4.5,145.39,-4.5,142.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,65.0,75.0,,,,,,,True
2026-12-05,post,Saint Mary's,Oklahoma St,4.34,160.93,-7.5,158.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,65.0,87.0,,,,,,,True
2026-12-05,post,North Dakota,UTEP,11.05,144.24,-11.5,145.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,79.0,75.0,,,,,,,True
2026-12-05,post,Wofford,Mercer,8.17,162.17,-4.5,164.5,Draft Kings,HOME,-4.5,-108.0,3.67,False,PASS,,0.0,HOME,-205.0,8.54,75.8,70.0,74.0,LOSS,-1.0,,,WIN,0.4878,True
2026-12-05,post,E Washington,N Colorado,-2.34,149.07,1.5,153.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,73.0,82.0,,,,,,,True
2026-12-05,post,Sacramento St,Utah Valley,8.15,153.74,-7.5,154.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,59.0,86.0,,,,,,,True
2026-12-05,post,San Diego,Wyoming,13.35,142.95,-8.5,145.5,Draft Kings,HOME,-8.5,-105.0,4.85,True,PASS,,0.0,PASS,,0.0,,62.0,65.0,LOSS,-1.0,,,,,True
2026-12-05,post,Northwestern,BYU,10.96,148.79,-14.5,148.5,Draft Kings,AWAY,14.5,-111.0,3.54,False,PASS,,0.0,PASS,,0.0,,57.0,91.0,LOSS,-1.0,,,,,True
2026-12-05,post,USC,Oregon,-2.58,153.05,5.5,153.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,81.0,75.0,,,,,,,True
2026-12-05,post,Texas A&M-CC,Nicholls,-2.64,143.39,1.5,138.5,Draft Kings,PASS,,,0.0,False,OVER,138.5,4.89,PASS,,0.0,,86.0,66.0,,,WIN,0.9091,,,True
2026-12-05,post,Denver,SIUE,-2.84,133.67,-1.5,135.5,Draft Kings,AWAY,1.5,-111.0,4.34,True,PASS,,0.0,AWAY,100.0,9.59,59.6,56.0,58.0,LOSS,-1.0,,,LOSS,-1.0,True
2026-12-05,post,Oral Roberts,Arkansas,14.25,149.0,-22.5,152.5,Draft Kings,AWAY,22.5,-113.0,8.25,False,PASS,,0.0,PASS,,0.0,,69.0,80.0,WIN,0.885,,,,,True
2026-12-05,post,Virginia Tech,West Virginia,10.07,150.86,-7.5,142.5,Draft Kings,PASS,,,0.0,False,OVER,142.5,8.36,PASS,,0.0,,59.0,64.0,,,LOSS,-1.0,,,True
2026-12-05,post,New Hampshire,Boston U,8.29,137.8,-8.5,136.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,77.0,80.0,,,,,,,True
2026-12-05,post,UNLV,San Diego St,10.72,154.7,-8.5,155.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,62.0,87.0,,,,,,,True
2026-12-05,post,Temple,Penn,1.15,154.83,2.5,151.5,Draft Kings,HOME,2.5,-111.0,3.65,False,PASS,,0.0,HOME,120.0,8.46,53.9,88.0,94.0,WIN,0.9009,,,WIN,1.2,True
2026-12-05,post,Miami OH,Buffalo,-5.09,155.56,6.5,155.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,72.0,75.0,,,,,,,True
2026-12-05,post,Samford,Tennessee Tech,12.41,171.33,-8.5,171.5,Draft Kings,HOME,-8.5,-108.0,3.91,False,PASS,,0.0,PASS,,0.0,,101.0,108.0,LOSS,-1.0,,,,,True
2026-12-05,post,Idaho,Portland St,9.12,153.53,-6.5,149.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,71.0,78.0,,,,,,,True
2026-12-05,post,CSU Northridge,Bakersfield,5.11,158.06,1.5,161.5,Draft Kings,HOME,1.5,-112.0,6.61,True,PASS,,0.0,HOME,102.0,17.38,66.9,90.0,84.0,LOSS,-1.0,,,LOSS,-1.0,True
2026-12-05,post,Stetson,Miami,28.42,151.74,-35.5,153.5,Draft Kings,AWAY,35.5,-109.0,7.08,False,PASS,,0.0,PASS,,0.0,,61.0,102.0,LOSS,-1.0,,,,,True
2026-12-05,post,Hou Christian,McNeese,5.1,147.2,-9.5,141.5,Draft Kings,AWAY,9.5,-108.0,4.4,True,OVER,141.5,5.7,PASS,,0.0,,72.0,92.0,LOSS,-1.0,WIN,0.885,,,True
2026-12-05,post,SMU,DePaul,11.46,152.71,-7.5,143.5,Draft Kings,HOME,-7.5,-109.0,3.96,False,OVER,143.5,9.21,PASS,,0.0,,61.0,57.0,LOSS,-1.0,LOSS,-1.0,,,True
2026-12-05,post,Kennesaw St,Austin Peay,2.76,153.5,-1.5,156.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,84.0,66.0,,,,,,,True
2026-12-05,post,Texas St,Houston,17.91,141.16,-23.5,136.5,Draft Kings,AWAY,23.5,-113.0,5.59,False,OVER,136.5,4.66,PASS,,0.0,,51.0,73.0,WIN,0.885,LOSS,-1.0,,,True
2026-12-05,post,UAB,Troy,-0.04,147.1,2.5,148.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,84.0,75.0,,,,,,,True
2026-12-05,post,Kent State,Toledo,5.95,150.22,-1.5,153.5,Draft Kings,HOME,-1.5,-110.0,4.45,True,PASS,,0.0,HOME,-125.0,13.89,69.4,72.0,56.0,LOSS,-1.0,,,LOSS,-1.0,True
2026-12-05,post,Tennessee St,Florida A&M,-17.32,148.24,18.5,150.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,93.0,56.0,,,,,,,True
2026-12-05,post,UT Rio Grande,LSU N Orleans,-5.07,149.86,3.5,148.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,78.0,73.0,,,,,,,True
2026-12-05,post,Montana,Utah State,23.79,150.15,-24.5,151.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,47.0,97.0,,,,,,,True
2026-12-05,post,UMass Lowell,Boston College,8.69,136.56,-16.5,136.5,Draft Kings,AWAY,16.5,-106.0,7.81,False,PASS,,0.0,PASS,,0.0,,59.0,75.0,WIN,0.9434,,,,,True
2026-12-05,post,Charleston So,SC State,-2.27,150.25,1.5,149.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,54.0,59.0,,,,,,,True
2026-12-05,post,Army,UAlbany,1.53,143.55,-2.5,141.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,93.0,86.0,,,,,,,True
2026-12-05,post,Long Beach St,Fullerton,11.6,163.55,-8.5,156.5,Draft Kings,PASS,,,0.0,False,OVER,156.5,7.05,PASS,,0.0,,91.0,84.0,,,WIN,0.885,,,True
2026-12-05,post,S Dakota St,Abilene Chrstn,0.8,151.2,-1.5,147.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,75.0,58.0,,,,,,,True
2026-12-05,post,Boise St,Wichita St,7.66,162.58,-4.5,161.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,75.0,93.0,,,,,,,True
2026-12-05,post,Bethune,Marshall,7.57,153.6,-6.5,152.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,74.0,86.0,,,,,,,True
2026-12-05,post,Kansas City,Duquesne,6.8,139.13,-9.5,139.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,76.0,71.0,,,,,,,True
2026-12-05,post,South Dakota,San Francisco,6.79,141.4,-8.5,142.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,58.0,79.0,,,,,,,True
2026-12-05,post,N'Western St,Lamar,15.07,151.81,-13.5,150.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,70.0,69.0,,,,,,,True
2026-12-05,post,Valparaiso,UNC Wilmington,5.92,154.67,-5.5,154.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,77.0,87.0,,,,,,,True
2026-12-05,post,Villanova,Saint Joseph's,-4.82,147.62,9.5,146.5,Draft Kings,HOME,9.5,-108.0,4.68,True,PASS,,0.0,PASS,,0.0,,74.0,68.0,WIN,0.9259,,,,,True
2026-12-05,post,Xavier,Cincinnati,8.86,152.67,-3.5,153.5,Draft Kings,HOME,-3.5,-108.0,5.36,True,PASS,,0.0,HOME,-175.0,13.92,77.6,81.0,95.0,WIN,0.9259,,,WIN,0.5714,True
2026-12-05,post,Purdue,Iowa State,6.36,140.36,-9.5,138.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,43.0,69.0,,,,,,,True
2026-12-05,post,Santa Clara,Grand Canyon,6.31,164.43,-7.5,164.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,78.0,83.0,,,,,,,True
2026-12-05,post,Montana St,N Arizona,-8.24,143.76,6.5,139.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,61.0,80.0,,,,,,,True
2026-12-05,post,FGCU,Pepperdine,4.46,152.79,-9.5,149.5,Draft Kings,AWAY,9.5,-104.0,5.04,True,PASS,,0.0,PASS,,0.0,,67.0,75.0,WIN,0.9615,,,,,True
2026-12-05,post,MTSU,Belmont,4.27,140.25,-6.5,141.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,65.0,71.0,,,,,,,True
2026-12-05,post,East Texas A&M,SF Austin,13.1,149.09,-12.5,142.5,Draft Kings,PASS,,,0.0,False,OVER,142.5,6.59,PASS,,0.0,,66.0,73.0,,,LOSS,-1.0,,,True
2026-12-05,post,Weber St,Southern Utah,3.28,158.1,-3.5,160.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,78.0,77.0,,,,,,,True
2026-12-05,post,Southern Miss,Oregon St,18.17,160.8,-17.5,158.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,85.0,99.0,,,,,,,True
2026-12-05,post,Hampton,Howard,8.58,135.83,-7.5,136.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,60.0,64.0,,,,,,,True
2026-12-05,post,Seattle U,San José St,-2.32,148.04,2.5,146.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,73.0,62.0,,,,,,,True
2026-12-05,post,Idaho St,Utah Tech,-0.03,150.26,-3.5,152.5,DraftKings,AWAY,3.5,-115.0,3.53,False,PASS,,0.0,AWAY,136.0,7.73,50.1,74.0,84.0,LOSS,-1.0,,,LOSS,-1.0,True
2026-12-05,post,Cal Poly,Santa Barbara,16.07,156.21,-11.5,159.5,DraftKings,HOME,-11.5,-113.0,4.57,True,PASS,,0.0,PASS,,0.0,,56.0,72.0,WIN,0.885,,,,,True
2026-12-05,post,CA Baptist,UC Riverside,12.25,151.12,-7.5,139.5,DraftKings,HOME,-7.5,-108.0,4.75,True,OVER,139.5,11.62,PASS,,0.0,,73.0,62.0,LOSS,-1.0,LOSS,-1.0,,,True
2026-12-05,post,Colorado St,Colorado,6.31,151.27,-3.5,150.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,HOME,-166.0,8.11,70.5,60.0,75.0,,,,,WIN,0.6024,True
2026-12-05,post,UC San Diego,UC Irvine,12.65,156.79,-6.5,154.5,DraftKings,HOME,-6.5,-112.0,6.15,True,PASS,,0.0,PASS,,0.0,,57.0,77.0,WIN,0.8929,,,,,True
2026-12-05,post,Gonzaga,UCLA,3.35,148.5,-1.5,151.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,81.0,89.0,,,,,,,True
2026-12-06,in,Vermont,Florida,24.72,143.86,-31.5,140.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,11.0,20.0,,,,,,,False
2026-12-06,in,UT Martin,South Carolina,8.71,138.19,-12.5,136.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,12.0,15.0,,,,,,,False
2026-12-06,in,Maryland,Ohio State,7.95,156.77,-7.5,154.5,DraftKings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,9.0,14.0,,,,,,,False
2026-12-06,pre,Wake Forest,UMass,-8.34,144.86,10.5,146.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,American,UCF,11.71,156.59,-14.5,151.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Le Moyne,Clemson,16.21,145.17,-25.5,144.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Mount St Marys,Canisius,-0.74,140.86,4.5,141.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Princeton,Northeastern,-3.05,149.25,1.5,149.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Marist,Iona,5.72,130.5,-5.5,124.5,Draft Kings,PASS,,,0.0,False,OVER,124.5,6.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,S Indiana,Indiana St,10.37,143.03,-10.5,143.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Fairfield,Merrimack,4.15,131.56,-6.5,128.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,SE Missouri,Saint Louis,19.23,162.17,-22.5,161.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Navy,Air Force,11.1,155.19,-8.5,150.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Louisiana,Tulane,7.36,135.97,-4.5,134.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Rider,Niagara,3.99,146.67,-5.5,140.5,Draft Kings,PASS,,,0.0,False,OVER,140.5,6.17,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Siena,Quinnipiac,-7.0,163.7,4.5,165.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Sacred Heart,Saint Peter's,-0.51,138.98,-1.5,135.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Davidson,Charleston,-3.74,147.45,1.5,148.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,North Alabama,Charlotte,14.13,152.05,-15.5,146.5,Draft Kings,PASS,,,0.0,False,OVER,146.5,5.55,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Butler,North Carolina,3.63,158.55,-6.5,156.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Little Rock,Arkansas St,13.72,172.96,-10.5,170.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Brown,C Connecticut,-2.31,131.27,4.5,130.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Pacific,Stanford,7.24,136.28,-11.5,134.5,Draft Kings,AWAY,11.5,-116.0,4.26,True,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Murray St,Georgia Tech,-15.29,166.38,9.5,169.5,Draft Kings,AWAY,-9.5,-114.0,5.79,True,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,E Kentucky,Auburn,24.01,148.99,-31.5,152.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,AR-Pine Bluff,Texas A&M,45.92,164.02,-49.5,169.5,Draft Kings,PASS,,,0.0,False,UNDER,169.5,5.48,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Longwood,James Madison,15.58,158.53,-9.5,158.5,Draft Kings,HOME,-9.5,-112.0,6.08,True,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Miss Valley St,North Texas,17.0,140.96,-22.5,141.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Louisiana Tech,Jax State,1.47,137.57,-2.5,133.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,N Dakota St,Washington St,11.21,149.41,-10.5,148.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Kansas,Missouri,-5.58,153.62,5.5,152.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,NC State,Tennessee,-1.36,142.86,-4.5,146.5,Draft Kings,AWAY,4.5,-105.0,5.86,True,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Tulsa,Missouri St,-6.71,138.86,10.5,141.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
2026-12-06,pre,Vanderbilt,California,-7.09,148.35,9.5,150.5,Draft Kings,PASS,,,0.0,False,PASS,,0.0,PASS,,0.0,,,,,,,,,,False
```
